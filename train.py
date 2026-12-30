"""Train, evaluate, version, and gate the Hybrid Anaemia Detection model."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Train and version the Anaemia Hybrid ML model.")
    parser.add_argument("--version", default="v1.0.0", help="Semantic model version tag, e.g. v1.0.0")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to CSV dataset")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Artifact output directory")
    parser.add_argument("--sample", type=int, default=0, help="Optional stratified row cap for fast CI runs")
    parser.add_argument("--min-f1", type=float, default=0.90, help="Minimum F1 score (0..1) required to pass")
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

    df = pd.read_csv(args.dataset).dropna()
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
    }

    metadata_path = args.output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if not args.no_sync_hf_metadata and HF_METADATA_PATH.parent.exists():
        HF_METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(metadata, indent=2))

    if f1 < args.min_f1:
        raise SystemExit(f"Quality gate failed: F1 {f1:.4f} < threshold {args.min_f1:.4f}")


if __name__ == "__main__":
    main()
