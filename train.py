"""Validate data, train, evaluate, version, and log to MLflow for the Hybrid Anaemia model."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "media" / "anemia_balanced_100000.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "media"
HF_METADATA_PATH = BASE_DIR / "hf_space" / "metadata.json"

REQUIRED_COLUMNS = ("Gender", "Hemoglobin", "MCH", "MCHC", "MCV", "Anemia")
SKOPS_TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.utils._bunch.Bunch",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce schema, non-null, binary label, and clinical value range checks."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    clean_df = df[list(REQUIRED_COLUMNS)].dropna().copy()
    if len(clean_df) < 100:
        raise ValueError(f"Dataset too small after dropna: {len(clean_df)} rows (min 100)")

    for col in REQUIRED_COLUMNS:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="raise")

    invalid_gender = ~clean_df["Gender"].isin([0, 1, 0.0, 1.0])
    if invalid_gender.any():
        raise ValueError("Invalid Gender values found outside {0, 1}")

    invalid_target = ~clean_df["Anemia"].isin([0, 1, 0.0, 1.0])
    if invalid_target.any():
        raise ValueError("Invalid Anemia target values found outside {0, 1}")

    for col in ("Hemoglobin", "MCH", "MCHC", "MCV"):
        if (clean_df[col] <= 0).any():
            raise ValueError(f"Non-positive clinical values found in {col}")

    return clean_df


def compute_baseline_stats(X: pd.DataFrame, y: pd.Series) -> dict:
    """Compute per-feature summary stats and reference histograms for drift (PSI) monitoring."""
    features = {}
    for col in X.columns:
        vals = X[col].astype(float).to_numpy()
        col_min = float(np.min(vals))
        col_max = float(np.max(vals))
        if col == "Gender":
            edges = np.array([-0.5, 0.5, 1.5], dtype=float)
        elif col_max > col_min:
            edges = np.linspace(col_min, col_max, 11)
        else:
            edges = np.array([col_min - 0.5, col_min + 0.5], dtype=float)

        counts, _ = np.histogram(vals, bins=edges)
        total = max(int(counts.sum()), 1)
        features[col] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals)), 6),
            "min": round(col_min, 6),
            "max": round(col_max, 6),
            "bin_edges": [round(float(e), 6) for e in edges],
            "bin_probs": [round(float(c / total), 6) for c in counts],
        }
    return {
        "positive_rate": round(float(y.mean()), 6),
        "features": features,
    }


def log_to_mlflow(
    args,
    metadata: dict,
    model,
    model_path: Path,
    scaler_path: Path,
    metadata_path: Path,
) -> bool:
    """Log parameters, metrics, artifacts, and registered model version to MLflow."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        if args.require_mlflow:
            raise SystemExit("Error: --require-mlflow set but mlflow is not installed.")
        print("Note: mlflow is not installed locally; skipping MLflow logging.")
        return False

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=f"hybrid-{args.version}"):
        mlflow.set_tags(
            {
                "model_version": args.version,
                "eval_only": str(args.eval_only),
                "dataset": metadata["dataset"],
            }
        )
        mlflow.log_params(
            {
                "version": args.version,
                "algorithm": "VotingClassifier(RandomForest+XGBoost)",
                "voting": "soft",
                "rf_n_estimators": 100,
                "rf_random_state": 42,
                "xgb_eval_metric": "logloss",
                "xgb_random_state": 42,
                "scaler": "StandardScaler",
                "sample_size": metadata["sample_size"],
                "test_size": metadata["test_size"],
                "dataset_sha256": metadata["dataset_sha256"],
            }
        )
        mlflow.log_metrics(
            {
                "accuracy": metadata["accuracy"],
                "precision": metadata["precision"],
                "recall": metadata["recall"],
                "f1": metadata["f1"],
                "baseline_positive_rate": metadata["baseline_stats"]["positive_rate"],
            }
        )
        mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
        if model_path.exists():
            mlflow.log_artifact(str(model_path), artifact_path="artifacts")
        if scaler_path.exists():
            mlflow.log_artifact(str(scaler_path), artifact_path="artifacts")

        def _do_log(reg_name):
            kwargs = {"sk_model": model}
            if reg_name:
                kwargs["registered_model_name"] = reg_name
            try:
                mlflow.sklearn.log_model(
                    name="model",
                    skops_trusted_types=SKOPS_TRUSTED_TYPES,
                    **kwargs,
                )
            except TypeError:
                mlflow.sklearn.log_model(artifact_path="model", **kwargs)

        try:
            _do_log(args.registered_model)
        except Exception as exc:
            print(f"MLflow model registry fallback (logging artifact only): {exc}")
            _do_log(None)

    print(f"Logged run to MLflow experiment '{args.experiment}' ({tracking_uri})")
    return True


def main():
    parser = argparse.ArgumentParser(description="Validate, train, and version the Anaemia Hybrid ML model.")
    parser.add_argument("--version", default="v1.0.0", help="Semantic model version tag, e.g. v1.0.0")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to CSV dataset")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Artifact output directory")
    parser.add_argument("--sample", type=int, default=0, help="Optional stratified row cap for fast CI runs")
    parser.add_argument("--min-f1", type=float, default=0.90, help="Minimum F1 score (0..1) required to pass")
    parser.add_argument("--experiment", default="anaemia-detection", help="MLflow experiment name")
    parser.add_argument(
        "--registered-model",
        default="anaemia-hybrid-classifier",
        help="MLflow Model Registry name",
    )
    parser.add_argument(
        "--require-mlflow",
        action="store_true",
        help="Fail if mlflow is not installed",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate existing anemia_model.pkl and anemia_scaler.pkl and write metadata.json without retraining",
    )
    parser.add_argument(
        "--no-sync-hf-metadata",
        action="store_true",
        help="Do not copy metadata.json to hf_space/metadata.json",
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        raise SystemExit(f"Dataset not found: {args.dataset}")

    raw_df = pd.read_csv(args.dataset)
    df = validate_dataset(raw_df)
    if args.sample and args.sample < len(df):
        df, _ = train_test_split(df, train_size=args.sample, random_state=42, stratify=df["Anemia"])

    y = df["Anemia"]
    X = df.drop("Anemia", axis=1)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "anemia_model.pkl"
    scaler_path = args.output_dir / "anemia_scaler.pkl"

    if args.eval_only:
        if not model_path.exists() or not scaler_path.exists():
            raise SystemExit(f"Missing model/scaler in {args.output_dir} for --eval-only")
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        X_test_scaled = scaler.transform(X_test)
    else:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        xgb = XGBClassifier(eval_metric="logloss", random_state=42)
        model = VotingClassifier(estimators=[("rf", rf), ("xgb", xgb)], voting="soft")
        model.fit(X_train_scaled, y_train)

        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)

    y_pred = model.predict(X_test_scaled)
    accuracy = round(float(accuracy_score(y_test, y_pred)), 6)
    precision = round(float(precision_score(y_test, y_pred)), 6)
    recall = round(float(recall_score(y_test, y_pred)), 6)
    f1 = round(float(f1_score(y_test, y_pred)), 6)

    metadata = {
        "version": args.version,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": args.dataset.name,
        "dataset_sha256": sha256_file(args.dataset),
        "sample_size": int(len(df)),
        "test_size": int(len(y_test)),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "model_type": "VotingClassifier(RandomForestClassifier + XGBClassifier, voting='soft')",
        "baseline_stats": compute_baseline_stats(X, y),
    }

    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if not args.no_sync_hf_metadata and HF_METADATA_PATH.parent.exists():
        HF_METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    log_to_mlflow(args, metadata, model, model_path, scaler_path, metadata_path)
    print(json.dumps(metadata, indent=2))

    if f1 < args.min_f1:
        raise SystemExit(f"Quality gate failed: F1 {f1:.4f} < threshold {args.min_f1:.4f}")


if __name__ == "__main__":
    main()
