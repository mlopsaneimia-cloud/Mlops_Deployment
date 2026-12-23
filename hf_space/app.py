"""FastAPI inference, XAI (SHAP/LIME), analytics, and training API for Hugging Face Spaces."""

import base64
import io
import threading
import time
from pathlib import Path

import joblib
import lime.lime_tabular
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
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
DATASET_PATH = BASE_DIR / "anemia_balanced_100000.csv"

FEATURE_COLS = ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]
DISPLAY_NAMES = ["Gender", "Hb", "MCH", "MCHC", "MCV"]

app = FastAPI(title="Anaemia Detection XAI API", version="1.0.0")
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
    "df_clean": None,
    "lime_bg_scaled": None,
    "shap_bg_scaled": None,
    "analytics_charts": None,
}


class PredictRequest(BaseModel):
    Gender: float
    Hemoglobin: float
    MCH: float
    MCHC: float
    MCV: float


def _load_artifacts():
    """Load model, scaler, and background dataset samples once into memory."""
    with _state_lock:
        if _state["model"] is None:
            if not MODEL_PATH.exists() or not SCALER_PATH.exists():
                raise FileNotFoundError("Missing anemia_model.pkl or anemia_scaler.pkl in Space.")
            _state["model"] = joblib.load(MODEL_PATH)
            _state["scaler"] = joblib.load(SCALER_PATH)

        if _state["df_clean"] is None and DATASET_PATH.exists():
            df_clean = pd.read_csv(DATASET_PATH).dropna()
            _state["df_clean"] = df_clean
            df_bg = df_clean.sample(min(200, len(df_clean)), random_state=42)
            bg_scaled = _state["scaler"].transform(df_bg[FEATURE_COLS])
            _state["lime_bg_scaled"] = bg_scaled
            _state["shap_bg_scaled"] = bg_scaled[:15]

    return (
        _state["model"],
        _state["scaler"],
        _state["df_clean"],
        _state["lime_bg_scaled"],
        _state["shap_bg_scaled"],
    )


def _fig_to_base64(fig, **savefig_kwargs) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", **savefig_kwargs)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.on_event("startup")
def warmup():
    if MODEL_PATH.exists() and SCALER_PATH.exists():
        _load_artifacts()


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_ready": MODEL_PATH.exists() and SCALER_PATH.exists(),
        "dataset_ready": DATASET_PATH.exists(),
    }


@app.post("/predict")
def predict(payload: PredictRequest):
    try:
        model, scaler, _, lime_bg_scaled, shap_bg_scaled = _load_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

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

    return {
        "result": result,
        "confidence": confidence,
        "risk_level": risk_level,
        "inputs": inputs,
        "xai": xai,
    }


@app.get("/analytics")
def analytics():
    _, _, df, _, _ = _load_artifacts()
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found in Space.")

    if _state["analytics_charts"] is not None:
        return {"charts": _state["analytics_charts"]}

    charts = {}
    with _plot_lock:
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
    return {"charts": charts}


@app.post("/train")
def train():
    _, _, data, _, _ = _load_artifacts()
    if data is None:
        raise HTTPException(status_code=404, detail="Dataset not found in Space.")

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

    return {
        "results": results,
        "hybrid_accuracy": hybrid_res["accuracy"],
        "message": "Hybrid Model benchmark completed on Hugging Face Space",
    }
