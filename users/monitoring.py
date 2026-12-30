"""Pure-Python model performance, operational metrics, and data drift (PSI / Z-shift) computation."""

import json
import math
import statistics
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.utils import timezone

from .models import InferenceLog, PredictionHistoryModel

FEATURE_FIELD_MAP = (
    ("Gender", "gender"),
    ("Hemoglobin", "hemoglobin"),
    ("MCH", "mch"),
    ("MCHC", "mchc"),
    ("MCV", "mcv"),
)

MIN_DRIFT_SAMPLES = 5
PSI_MODERATE = 0.10
PSI_HIGH = 0.25


def load_model_metadata() -> dict:
    """Load baseline model metadata and feature distributions from hf_space/ or media/."""
    base_dir = Path(settings.BASE_DIR)
    for candidate in (base_dir / "hf_space" / "metadata.json", base_dir / "media" / "metadata.json"):
        if candidate.exists():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {"version": "v1.0.0"}


def _bin_index(val: float, edges: list[float]) -> int:
    num_bins = len(edges) - 1
    if num_bins <= 1:
        return 0
    if val < edges[0]:
        return 0
    if val >= edges[-1]:
        return num_bins - 1
    for idx in range(num_bins):
        if edges[idx] <= val < edges[idx + 1]:
            return idx
    return num_bins - 1


def _compute_psi(values: list[float], edges: list[float], expected_probs: list[float]) -> float:
    num_bins = len(expected_probs)
    if not values or num_bins == 0 or len(edges) != num_bins + 1:
        return 0.0

    counts = [0] * num_bins
    for v in values:
        counts[_bin_index(v, edges)] += 1

    total = len(values)
    eps = 1e-6
    psi = 0.0
    for actual_count, exp_p in zip(counts, expected_probs):
        actual_p = max(actual_count / total, eps)
        expected_p = max(float(exp_p), eps)
        psi += (actual_p - expected_p) * math.log(actual_p / expected_p)
    return round(psi, 4)


def _drift_label(psi: float, sample_count: int) -> str:
    if sample_count < MIN_DRIFT_SAMPLES:
        return "Insufficient Data"
    if psi >= PSI_HIGH:
        return "Significant Drift"
    if psi >= PSI_MODERATE:
        return "Moderate Drift"
    return "Healthy"


def compute_monitoring_report() -> dict:
    """Build a complete monitoring snapshot of model performance, traffic metrics, and feature drift."""
    metadata = load_model_metadata()
    baseline_stats = metadata.get("baseline_stats") or {}
    baseline_features = baseline_stats.get("features") or {}
    baseline_pos_rate = float(baseline_stats.get("positive_rate", 0.5))

    rows = list(
        InferenceLog.objects.order_by("-created_at").values(
            "gender",
            "hemoglobin",
            "mch",
            "mchc",
            "mcv",
            "result",
            "confidence",
            "risk_level",
            "model_version",
            "latency_ms",
            "created_at",
        )
    )
    if not rows:
        rows = [
            {**r, "latency_ms": None}
            for r in PredictionHistoryModel.objects.order_by("-created_at").values(
                "gender",
                "hemoglobin",
                "mch",
                "mchc",
                "mcv",
                "result",
                "confidence",
                "risk_level",
                "model_version",
                "created_at",
            )
        ]

    total = len(rows)
    cutoff_24h = timezone.now() - timedelta(hours=24)
    last_24h = sum(1 for r in rows if r["created_at"] >= cutoff_24h)

    confidences = [float(r["confidence"]) for r in rows]
    latencies = sorted(float(r["latency_ms"]) for r in rows if r["latency_ms"] is not None)
    positives = sum(1 for r in rows if r["result"] == "Anaemia Detected")

    risk_counts = {"high": 0, "medium": 0, "low": 0}
    version_counts: dict[str, int] = {}
    for r in rows:
        rl = (r["risk_level"] or "").lower()
        if "high" in rl:
            risk_counts["high"] += 1
        elif "medium" in rl:
            risk_counts["medium"] += 1
        else:
            risk_counts["low"] += 1
        ver = r["model_version"] or "v1.0.0"
        version_counts[ver] = version_counts.get(ver, 0) + 1

    live_pos_rate = round(positives / total, 4) if total else None
    pos_rate_delta = round(live_pos_rate - baseline_pos_rate, 4) if live_pos_rate is not None else None

    p95_latency = None
    if latencies:
        p95_idx = min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)
        p95_latency = round(latencies[p95_idx], 2)

    feature_drift = []
    max_psi = 0.0
    for feat_name, db_field in FEATURE_FIELD_MAP:
        base = baseline_features.get(feat_name, {})
        base_mean = base.get("mean")
        base_std = base.get("std")
        edges = base.get("bin_edges") or []
        probs = base.get("bin_probs") or []

        vals = [float(r[db_field]) for r in rows]
        live_mean = round(statistics.mean(vals), 4) if vals else None
        live_std = round(statistics.pstdev(vals), 4) if len(vals) > 1 else (0.0 if vals else None)

        z_shift = None
        if live_mean is not None and base_mean is not None and base_std:
            z_shift = round((live_mean - float(base_mean)) / float(base_std), 3)

        psi = _compute_psi(vals, edges, probs) if vals else 0.0
        if total >= MIN_DRIFT_SAMPLES:
            max_psi = max(max_psi, psi)

        feature_drift.append(
            {
                "feature": feat_name,
                "baseline_mean": round(float(base_mean), 3) if base_mean is not None else None,
                "baseline_std": round(float(base_std), 3) if base_std is not None else None,
                "live_mean": live_mean,
                "live_std": live_std,
                "mean_shift_z": z_shift,
                "psi": psi,
                "status": _drift_label(psi, total),
            }
        )

    if total < MIN_DRIFT_SAMPLES:
        overall_drift = "Insufficient Data"
    elif max_psi >= PSI_HIGH or (pos_rate_delta is not None and abs(pos_rate_delta) >= 0.25):
        overall_drift = "Significant Drift"
    elif max_psi >= PSI_MODERATE or (pos_rate_delta is not None and abs(pos_rate_delta) >= 0.15):
        overall_drift = "Moderate Drift"
    else:
        overall_drift = "Healthy"

    return {
        "model": {
            "version": metadata.get("version", "v1.0.0"),
            "trained_at": metadata.get("trained_at"),
            "model_type": metadata.get("model_type"),
            "dataset": metadata.get("dataset"),
            "dataset_sha256": metadata.get("dataset_sha256"),
            "sample_size": metadata.get("sample_size"),
            "test_size": metadata.get("test_size"),
            "accuracy": metadata.get("accuracy"),
            "precision": metadata.get("precision"),
            "recall": metadata.get("recall"),
            "f1": metadata.get("f1"),
            "baseline_positive_rate": baseline_pos_rate,
        },
        "traffic": {
            "total_predictions": total,
            "last_24h_predictions": last_24h,
            "avg_confidence": round(statistics.mean(confidences), 2) if confidences else None,
            "min_confidence": round(min(confidences), 2) if confidences else None,
            "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else None,
            "p95_latency_ms": p95_latency,
            "live_positive_rate": live_pos_rate,
            "positive_rate_delta": pos_rate_delta,
            "risk_distribution": risk_counts,
            "version_counts": version_counts,
        },
        "drift": {
            "overall_status": overall_drift,
            "max_psi": round(max_psi, 4),
            "min_samples_required": MIN_DRIFT_SAMPLES,
            "features": feature_drift,
        },
        "live_rows": [
            {
                "Gender": float(r["gender"]),
                "Hemoglobin": float(r["hemoglobin"]),
                "MCH": float(r["mch"]),
                "MCHC": float(r["mchc"]),
                "MCV": float(r["mcv"]),
                "prediction": 1 if r["result"] == "Anaemia Detected" else 0,
                "confidence": float(r["confidence"]),
            }
            for r in rows[:200]
        ],
    }
