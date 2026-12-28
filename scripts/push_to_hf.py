"""Upload the FastAPI + Gradio inference app, model artifacts, and dataset to Hugging Face Spaces."""

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SPACE_FILES = (
    (BASE_DIR / "hf_space" / "README.md", "README.md"),
    (BASE_DIR / "hf_space" / "requirements.txt", "requirements.txt"),
    (BASE_DIR / "hf_space" / "app.py", "app.py"),
    (BASE_DIR / "hf_space" / "background_200.csv", "background_200.csv"),
    (BASE_DIR / "media" / "anemia_model.pkl", "anemia_model.pkl"),
    (BASE_DIR / "media" / "anemia_scaler.pkl", "anemia_scaler.pkl"),
    (BASE_DIR / "media" / "anemia_balanced_100000.csv", "anemia_balanced_100000.csv"),
)


def main():
    parser = argparse.ArgumentParser(description="Push Space app and model artifacts to Hugging Face Hub.")
    parser.add_argument(
        "--repo-id",
        default=os.environ.get("HF_REPO_ID", "Akhya/anemia_prediction"),
        help="Target Hugging Face Space repository ID, e.g. Akhya/anemia_prediction",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Hugging Face Write access token (or set HF_TOKEN env var).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private if it does not exist yet.",
    )
    args = parser.parse_args()

    if not args.repo_id or "/" not in args.repo_id:
        raise SystemExit("Error: Provide --repo-id <username>/<repo-name> or set HF_REPO_ID.")
    if not args.token:
        raise SystemExit("Error: Provide --token <hf_write_token> or set HF_TOKEN.")

    for local_path, _ in SPACE_FILES:
        if not local_path.exists():
            raise SystemExit(f"Error: Missing required file {local_path}")

    api = HfApi(token=args.token)
    if not api.repo_exists(repo_id=args.repo_id, repo_type="space"):
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="gradio",
            private=args.private,
            exist_ok=True,
        )

    for local_path, path_in_repo in SPACE_FILES:
        size_mb = local_path.stat().st_size / (1024 * 1024)
        print(f"Uploading {path_in_repo} ({size_mb:.2f} MB) to {args.repo_id}...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=path_in_repo,
            repo_id=args.repo_id,
            repo_type="space",
            commit_message=f"Update {path_in_repo}",
        )

    owner, space_name = args.repo_id.split("/", 1)
    space_slug = f"{owner}-{space_name}".lower().replace("_", "-")
    print(f"Done! Space page: https://huggingface.co/spaces/{args.repo_id}")
    print(f"API base URL: https://{space_slug}.hf.space")


if __name__ == "__main__":
    main()
