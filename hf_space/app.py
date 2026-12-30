"""FastAPI + Gradio inference, XAI (SHAP/LIME), analytics, and training Space."""

import base64
import gc
import io
import json
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("GRADIO_SSR_MODE", "False")

import joblib
import lime.lime_tabular
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "anemia_model.pkl"
SCALER_PATH = BASE_DIR / "anemia_scaler.pkl"
BG_PATH = BASE_DIR / "background_200.csv"
DATASET_PATH = BASE_DIR / "anemia_balanced_100000.csv"
METADATA_PATH = BASE_DIR / "metadata.json"

FEATURE_COLS = ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]
DISPLAY_NAMES = ["Gender", "Hb", "MCH", "MCHC", "MCV"]

@asynccontextmanager
async def lifespan(_app: FastAPI):
    if MODEL_PATH.exists() and SCALER_PATH.exists():
        _load_artifacts()
    yield


app = FastAPI(title="Anaemia Detection XAI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_plot_lock = threading.Lock()
_state_lock = threading.Lock()
_state = {
    "model": None,
    "scaler": None,
    "lime_bg_scaled": None,
    "shap_bg_scaled": None,
    "analytics_charts": None,
    "evidently_ref_df": None,
}


class PredictRequest(BaseModel):
    Gender: float
    Hemoglobin: float
    MCH: float
    MCHC: float
    MCV: float


class DriftRow(BaseModel):
    Gender: float
    Hemoglobin: float
    MCH: float
    MCHC: float
    MCV: float
    prediction: int
    confidence: float


class DriftReportRequest(BaseModel):
    rows: list[DriftRow]


def _load_artifacts():
    """Load model, scaler, and 200-row XAI background sample once into memory."""
    with _state_lock:
        if _state["model"] is None:
            if not MODEL_PATH.exists() or not SCALER_PATH.exists():
                raise FileNotFoundError("Missing anemia_model.pkl or anemia_scaler.pkl in Space.")
            _state["model"] = joblib.load(MODEL_PATH)
            _state["scaler"] = joblib.load(SCALER_PATH)

        if _state["lime_bg_scaled"] is None:
            if BG_PATH.exists():
                df_bg = pd.read_csv(BG_PATH).dropna()
            elif DATASET_PATH.exists():
                df_clean = pd.read_csv(DATASET_PATH).dropna()
                df_bg = df_clean.sample(min(200, len(df_clean)), random_state=42)
            else:
                df_bg = None

            if df_bg is not None and not df_bg.empty:
                bg_scaled = _state["scaler"].transform(df_bg[FEATURE_COLS])
                _state["lime_bg_scaled"] = bg_scaled
                _state["shap_bg_scaled"] = bg_scaled[:15]

    return (
        _state["model"],
        _state["scaler"],
        _state["lime_bg_scaled"],
        _state["shap_bg_scaled"],
    )


def _fig_to_base64(fig, **savefig_kwargs) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", **savefig_kwargs)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _load_metadata() -> dict:
    if METADATA_PATH.exists():
        try:
            data = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("version"):
                return data
        except Exception:
            pass
    return {"version": "v1.0.0"}


@app.get("/health")
def health():
    meta = _load_metadata()
    return {
        "status": "ok",
        "model_version": meta.get("version", "v1.0.0"),
        "model_metadata": meta,
        "model_ready": MODEL_PATH.exists() and SCALER_PATH.exists(),
        "dataset_ready": DATASET_PATH.exists(),
    }


def _run_prediction(payload: PredictRequest) -> dict:
    t0 = time.perf_counter()
    model, scaler, lime_bg_scaled, shap_bg_scaled = _load_artifacts()

    inputs = {
        "Gender": payload.Gender,
        "Hemoglobin": payload.Hemoglobin,
        "MCH": payload.MCH,
        "MCHC": payload.MCHC,
        "MCV": payload.MCV,
    }
    input_df = pd.DataFrame([inputs], columns=FEATURE_COLS)
    input_scaled = scaler.transform(input_df)

    pred_val = int(model.predict(input_scaled)[0])
    prob = model.predict_proba(input_scaled)[0]
    confidence = round(float(np.max(prob)) * 100, 2)
    result = "Anaemia Detected" if pred_val == 1 else "No Anaemia Detected"

    risk_level = "Low Risk"
    if pred_val == 1:
        is_high = (inputs["Gender"] == 0 and inputs["Hemoglobin"] < 10) or (
            inputs["Gender"] == 1 and inputs["Hemoglobin"] < 11
        )
        risk_level = "High Risk" if is_high else "Medium Risk"

    xai = {"shap_plot": None, "shap_error": None, "lime_plot": None, "lime_error": None}

    if shap_bg_scaled is not None:
        try:
            explainer = shap.KernelExplainer(model.predict_proba, shap_bg_scaled)
            shap_vals = explainer.shap_values(input_scaled)
            if isinstance(shap_vals, list):
                vals = np.asarray(shap_vals[1][0], dtype=float)
            elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                vals = np.asarray(shap_vals[0, :, 1], dtype=float)
            else:
                vals = np.asarray(shap_vals[0], dtype=float)

            with _plot_lock:
                fig, ax = plt.subplots(figsize=(8, 4))
                bar_colors = ["red" if x > 0 else "green" for x in vals]
                ax.barh(DISPLAY_NAMES, vals, color=bar_colors)
                ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
                ax.set_title("Feature Impact (SHAP - Class: Anaemia)")
                ax.set_xlabel("SHAP Value (Impact on Model Output)")
                fig.tight_layout()
                xai["shap_plot"] = _fig_to_base64(fig)
        except Exception as exc:
            xai["shap_error"] = f"SHAP error: {exc}"
    else:
        xai["shap_error"] = "Dataset background unavailable in Space."

    if lime_bg_scaled is not None:
        try:
            lime_explainer = lime.lime_tabular.LimeTabularExplainer(
                lime_bg_scaled,
                feature_names=DISPLAY_NAMES,
                class_names=["No Anaemia", "Anaemia"],
                mode="classification",
                random_state=42,
            )
            exp = lime_explainer.explain_instance(input_scaled[0], model.predict_proba)
            with _plot_lock:
                fig = exp.as_pyplot_figure()
                fig.suptitle("Feature Contribution (LIME)")
                fig.tight_layout()
                xai["lime_plot"] = _fig_to_base64(fig, bbox_inches="tight")
        except Exception as exc:
            xai["lime_error"] = f"LIME error: {exc}"
    else:
        xai["lime_error"] = "Dataset background unavailable in Space."

    meta = _load_metadata()
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "result": result,
        "confidence": confidence,
        "risk_level": risk_level,
        "model_version": meta.get("version", "v1.0.0"),
        "latency_ms": latency_ms,
        "inputs": inputs,
        "xai": xai,
    }


@app.post("/predict")
def predict(payload: PredictRequest):
    try:
        return _run_prediction(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/analytics")
def analytics():
    if _state["analytics_charts"] is not None:
        return {"charts": _state["analytics_charts"]}

    if not DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="Dataset not found in Space.")

    df = pd.read_csv(DATASET_PATH).dropna()
    charts = {}
    with _plot_lock:
        if _state["analytics_charts"] is not None:
            return {"charts": _state["analytics_charts"]}

        fig = plt.figure(figsize=(6, 4))
        sns.countplot(x="Anemia", data=df, palette="viridis")
        plt.title("Anaemia vs Non-Anaemia Distribution")
        charts["count_plot"] = _fig_to_base64(fig)

        fig = plt.figure(figsize=(6, 4))
        sns.countplot(x="Gender", hue="Anemia", data=df, palette="magma")
        plt.title("Gender-wise Anaemia Distribution")
        charts["gender_plot"] = _fig_to_base64(fig)

        fig = plt.figure(figsize=(6, 4))
        sns.histplot(df["Hemoglobin"], kde=True, color="red")
        plt.title("Hemoglobin Level Distribution")
        charts["hb_plot"] = _fig_to_base64(fig)

        fig = plt.figure(figsize=(8, 6))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Feature Correlation Heatmap")
        charts["corr_plot"] = _fig_to_base64(fig)

        _state["analytics_charts"] = charts

    del df
    gc.collect()
    return {"charts": _state["analytics_charts"]}


@app.post("/train")
def train():
    if not DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="Dataset not found in Space.")

    data = pd.read_csv(DATASET_PATH).dropna()
    y = data["Anemia"]
    X = data.drop("Anemia", axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    results = []
    for name, model in models.items():
        start = time.time()
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        results.append(
            {
                "model_name": name,
                "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
                "precision": round(precision_score(y_test, preds) * 100, 2),
                "recall": round(recall_score(y_test, preds) * 100, 2),
                "f1": round(f1_score(y_test, preds) * 100, 2),
                "train_time": round(time.time() - start, 4),
            }
        )

    hybrid = VotingClassifier(
        estimators=[("rf", models["Random Forest"]), ("xgb", models["XGBoost"])],
        voting="soft",
    )
    start = time.time()
    hybrid.fit(X_train_scaled, y_train)
    y_pred = hybrid.predict(X_test_scaled)
    hybrid_res = {
        "model_name": "Hybrid (RF + XGB)",
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred) * 100, 2),
        "recall": round(recall_score(y_test, y_pred) * 100, 2),
        "f1": round(f1_score(y_test, y_pred) * 100, 2),
        "train_time": round(time.time() - start, 4),
    }
    results.append(hybrid_res)

    del data, X, y, X_train, X_test, X_train_scaled, X_test_scaled
    gc.collect()

    return {
        "results": results,
        "hybrid_accuracy": hybrid_res["accuracy"],
        "message": "Hybrid Model benchmark completed on Hugging Face Space",
    }


def _get_evidently_reference_df() -> pd.DataFrame:
    if _state["evidently_ref_df"] is not None:
        return _state["evidently_ref_df"]

    model, scaler, _, _ = _load_artifacts()
    if BG_PATH.exists():
        ref_df = pd.read_csv(BG_PATH).dropna()[FEATURE_COLS].copy()
    elif DATASET_PATH.exists():
        full_df = pd.read_csv(DATASET_PATH).dropna()
        ref_df = full_df.sample(min(200, len(full_df)), random_state=42)[FEATURE_COLS].copy()
    else:
        raise HTTPException(status_code=404, detail="Reference dataset unavailable in Space.")

    scaled = scaler.transform(ref_df[FEATURE_COLS])
    preds = model.predict(scaled)
    probs = model.predict_proba(scaled)
    ref_df["prediction"] = [int(p) for p in preds]
    ref_df["confidence"] = [round(float(np.max(pr)) * 100, 2) for pr in probs]
    _state["evidently_ref_df"] = ref_df
    return ref_df


@app.post("/drift_report")
def drift_report(payload: DriftReportRequest):
    if len(payload.rows) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 live predictions are required to run an Evidently AI drift report.",
        )

    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        try:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report
        except ImportError as exc:
            raise HTTPException(
                status_code=501, detail=f"Evidently AI unavailable in this Space: {exc}"
            ) from exc

    ref_df = _get_evidently_reference_df()
    cur_df = pd.DataFrame([row.model_dump() for row in payload.rows])
    cols = FEATURE_COLS + ["prediction", "confidence"]
    cur_df = cur_df[cols]

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_df[cols], current_data=cur_df)
    target = snapshot if snapshot is not None else report

    report_dict = target.as_dict() if hasattr(target, "as_dict") else target.dict()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
            tmp_path = tmp.name
        target.save_html(tmp_path)
        report_html = Path(tmp_path).read_text(encoding="utf-8")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    dataset_drift = False
    share_drifted = 0.0
    n_drifted = 0
    n_cols = len(cols)
    columns_summary = []

    for metric in report_dict.get("metrics", []):
        res = metric.get("result") or {}
        if "dataset_drift" in res:
            dataset_drift = bool(res.get("dataset_drift", False))
            share_drifted = round(float(res.get("share_of_drifted_columns", 0.0)), 4)
            n_drifted = int(res.get("number_of_drifted_columns", 0))
            n_cols = int(res.get("number_of_columns", n_cols))
        if "drift_by_columns" in res:
            for col_name, col_info in res["drift_by_columns"].items():
                columns_summary.append(
                    {
                        "column": col_name,
                        "stattest_name": col_info.get("stattest_name"),
                        "drift_score": round(float(col_info.get("drift_score", 0.0)), 6),
                        "drift_detected": bool(col_info.get("drift_detected", False)),
                    }
                )

        metric_name = str(metric.get("metric_name") or metric.get("metric_id") or "")
        val = metric.get("value")
        cfg = metric.get("config") or {}
        if "DriftedColumnsCount" in metric_name and isinstance(val, dict):
            n_drifted = int(val.get("count", 0))
            share_drifted = round(float(val.get("share", 0.0)), 4)
            drift_share = float(cfg.get("drift_share", 0.5))
            dataset_drift = share_drifted >= drift_share
        elif "ValueDrift" in metric_name and isinstance(val, (int, float)):
            col_name = cfg.get("column") or metric_name
            threshold = float(cfg.get("threshold", 0.05))
            method = cfg.get("method") or "auto"
            score = round(float(val), 6)
            is_distance = any(
                m in str(method).lower() for m in ("wasserstein", "psi", "jensen", "hellinger", "kl")
            )
            drifted = (score >= threshold) if is_distance else (score < threshold)
            columns_summary.append(
                {
                    "column": col_name,
                    "stattest_name": method,
                    "drift_score": score,
                    "drift_detected": drifted,
                }
            )

    return {
        "dataset_drift": dataset_drift,
        "share_of_drifted_columns": share_drifted,
        "number_of_drifted_columns": n_drifted,
        "number_of_columns": n_cols,
        "sample_size": len(cur_df),
        "columns": columns_summary,
        "report_html": report_html,
    }


try:
    import gradio as gr

    try:
        import spaces
    except ImportError:
        class _DummySpaces:
            @staticmethod
            def GPU(fn):
                return fn

        spaces = _DummySpaces()

    @spaces.GPU
    def _gradio_predict(gender_label, hb, mch, mchc, mcv):
        gender = 1.0 if gender_label == "Male" else 0.0
        out = _run_prediction(
            PredictRequest(Gender=gender, Hemoglobin=hb, MCH=mch, MCHC=mchc, MCV=mcv)
        )
        return f"{out['result']} ({out['confidence']}% | {out['risk_level']})"

    demo = gr.Interface(
        fn=_gradio_predict,
        inputs=[
            gr.Radio(["Female", "Male"], value="Female", label="Biological Gender"),
            gr.Number(value=10.5, label="Hemoglobin (g/dL)"),
            gr.Number(value=24.0, label="MCH (pg)"),
            gr.Number(value=30.0, label="MCHC (g/dL)"),
            gr.Number(value=78.0, label="MCV (fL)"),
        ],
        outputs=gr.Textbox(label="Prediction"),
        title="Anaemia Detection XAI API",
        description="Inference & Explainable AI (SHAP/LIME) backend for the Django clinical portal.",
    )
    app = gr.mount_gradio_app(app, demo, path="/", ssr_mode=False)
except ImportError:
    @app.get("/")
    def root():
        return health()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
