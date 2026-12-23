"""Model artifact registry with Hugging Face Hub fallback and in-memory caching."""

import logging
import os
import threading
from django.conf import settings

logger = logging.getLogger("users")

MODEL_FILENAME = "anemia_model.pkl"
SCALER_FILENAME = "anemia_scaler.pkl"

_cache_lock = threading.Lock()
_cached_artifacts = {
    "model": None,
    "scaler": None,
    "model_mtime": None,
    "scaler_mtime": None,
}


def ensure_model_artifacts(force_download: bool = False) -> tuple[str, str]:
    """Ensure model and scaler exist in MEDIA_ROOT, downloading from Hugging Face Hub if needed."""
    media_dir = settings.MEDIA_ROOT
    os.makedirs(media_dir, exist_ok=True)

    model_path = os.path.join(media_dir, MODEL_FILENAME)
    scaler_path = os.path.join(media_dir, SCALER_FILENAME)

    missing = [
        fname
        for fname, fpath in ((MODEL_FILENAME, model_path), (SCALER_FILENAME, scaler_path))
        if force_download or not os.path.exists(fpath)
    ]

    if missing:
        repo_id = getattr(settings, "HF_REPO_ID", "").strip()
        if not repo_id:
            raise FileNotFoundError(
                f"Missing model artifact(s): {', '.join(missing)}. "
                "Train the model via /training/ or set HF_REPO_ID to download from Hugging Face Hub."
            )

        from huggingface_hub import hf_hub_download

        repo_type = getattr(settings, "HF_REPO_TYPE", "space").strip() or "space"
        token = getattr(settings, "HF_TOKEN", "").strip() or None
        for fname in missing:
            logger.info("Downloading %s from Hugging Face (%s) repo '%s'...", fname, repo_type, repo_id)
            hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                repo_type=repo_type,
                local_dir=media_dir,
                token=token,
                force_download=force_download,
            )
            logger.info("Downloaded %s to %s", fname, media_dir)

    return model_path, scaler_path


def load_model_and_scaler():
    """Return cached (model, scaler), reloading automatically if artifact files changed on disk."""
    model_path, scaler_path = ensure_model_artifacts()
    model_mtime = os.path.getmtime(model_path)
    scaler_mtime = os.path.getmtime(scaler_path)

    with _cache_lock:
        if (
            _cached_artifacts["model"] is None
            or _cached_artifacts["model_mtime"] != model_mtime
            or _cached_artifacts["scaler_mtime"] != scaler_mtime
        ):
            import joblib

            logger.info("Loading model and scaler from %s", settings.MEDIA_ROOT)
            _cached_artifacts["model"] = joblib.load(model_path)
            _cached_artifacts["scaler"] = joblib.load(scaler_path)
            _cached_artifacts["model_mtime"] = model_mtime
            _cached_artifacts["scaler_mtime"] = scaler_mtime

        return _cached_artifacts["model"], _cached_artifacts["scaler"]
