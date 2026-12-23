"""Upload trained Anaemia Detection model artifacts to a Hugging Face Hub repository."""

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

ARTIFACTS = ("anemia_model.pkl", "anemia_scaler.pkl")

MODEL_CARD = """---
tags:
- tabular-classification
- scikit-learn
- xgboost
- anaemia-detection
- explainable-ai
library_name: scikit-learn
---

# Anaemia Detection Hybrid Model (Random Forest + XGBoost)

Trained artifacts for the **Anaemia Detection with Explainable AI** Django application:
- `anemia_model.pkl`: Soft-voting ensemble (`RandomForestClassifier` + `XGBClassifier`)
- `anemia_scaler.pkl`: `StandardScaler` fitted on features `Gender, Hemoglobin, MCH, MCHC, MCV`
"""


def main():
    parser = argparse.ArgumentParser(description="Push model artifacts to Hugging Face Hub.")
    parser.add_argument(
        "--repo-id",
        default=os.environ.get("HF_REPO_ID", "Anei123/MLOPS_BEST_MODEL_ANIEMIA"),
        help="Target Hugging Face repository ID, e.g. Anei123/MLOPS_BEST_MODEL_ANIEMIA",
    )
    parser.add_argument(
        "--repo-type",
        choices=("model", "space"),
        default=os.environ.get("HF_REPO_TYPE", "space"),
        help="Hugging Face repository type: 'model' or 'space'.",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Hugging Face Write access token (or set HF_TOKEN env var).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the repository as private if it does not exist yet.",
    )
    args = parser.parse_args()

    if not args.repo_id or "/" not in args.repo_id:
        raise SystemExit("Error: Provide --repo-id <username>/<repo-name> or set HF_REPO_ID.")
    if not args.token:
        raise SystemExit("Error: Provide --token <hf_write_token> or set HF_TOKEN.")

    media_dir = BASE_DIR / "media"
    for filename in ARTIFACTS:
        artifact_path = media_dir / filename
        if not artifact_path.exists():
            raise SystemExit(f"Error: Missing {artifact_path}. Run training first.")

    api = HfApi(token=args.token)
    if args.repo_type == "model":
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    elif not api.repo_exists(repo_id=args.repo_id, repo_type="space"):
        api.create_repo(repo_id=args.repo_id, repo_type="space", space_sdk="static", private=args.private, exist_ok=True)

    for filename in ARTIFACTS:
        artifact_path = media_dir / filename
        print(f"Uploading {artifact_path.name} ({artifact_path.stat().st_size / (1024 * 1024):.2f} MB) to {args.repo_id} ({args.repo_type})...")
        api.upload_file(
            path_or_fileobj=str(artifact_path),
            path_in_repo=filename,
            repo_id=args.repo_id,
            repo_type=args.repo_type,
            commit_message=f"Upload {filename}",
        )

    if args.repo_type == "model":
        print(f"Uploading model card README.md to {args.repo_id}...")
        api.upload_file(
            path_or_fileobj=MODEL_CARD.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Update model card",
        )

    url_prefix = "spaces/" if args.repo_type == "space" else ""
    print(f"Done! Repository: https://huggingface.co/{url_prefix}{args.repo_id}")


if __name__ == "__main__":
    main()
