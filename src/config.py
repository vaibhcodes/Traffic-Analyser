"""Startup validation for config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = ("models", "tracking", "monitoring_zone", "preprocessing", "voting", "dashboard")


def _validate_norm_rect(rect: Any, label: str) -> None:
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        raise ValueError(f"{label} must be a 4-element list [x1, y1, x2, y2].")
    x1, y1, x2, y2 = (float(v) for v in rect)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"{label} coordinates must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 (got {rect}).")


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fail fast if config.yaml is missing required keys or has invalid values."""
    if not isinstance(cfg, dict):
        raise TypeError("config.yaml root must be a YAML mapping.")

    for sec in REQUIRED_SECTIONS:
        if sec not in cfg or not isinstance(cfg[sec], dict):
            raise ValueError(f"config.yaml missing required section '{sec}'.")

    m = cfg["models"]
    backend = str(m.get("ocr_backend", "")).lower()
    if backend not in ("paddleocr", "easyocr", "none"):
        raise ValueError(f"models.ocr_backend must be 'paddleocr', 'easyocr', or 'none' (got '{backend}').")

    plate_mode = str(m.get("plate_mode", "full_frame"))
    if plate_mode not in ("full_frame", "per_vehicle"):
        raise ValueError(f"models.plate_mode must be 'full_frame' or 'per_vehicle' (got '{plate_mode}').")

    if bool(m.get("allow_fallback", False)) and not m.get("fallback_backend"):
        raise ValueError("models.allow_fallback=true requires models.fallback_backend to be set.")

    device = str(m.get("device", "cpu")).lower()
    if device not in ("cpu", "gpu", "cuda"):
        raise ValueError(f"models.device must be 'cpu', 'gpu', or 'cuda' (got '{device}').")

    z = cfg["monitoring_zone"]
    _validate_norm_rect(z.get("rect"), "monitoring_zone.rect")
    cameras = z.get("cameras") or {}
    if isinstance(cameras, dict):
        for cam_id, cam_rect in cameras.items():
            _validate_norm_rect(cam_rect, f"monitoring_zone.cameras.{cam_id}")

    v = cfg["voting"]
    if int(v.get("min_reads_to_lock", 0)) < 1:
        raise ValueError("voting.min_reads_to_lock must be >= 1.")
    if not (0.0 < float(v.get("lock_confidence", 0.0)) <= 1.0):
        raise ValueError("voting.lock_confidence must be in (0, 1].")
    if int(v.get("max_ocr_crops_per_track", 5)) < 1:
        raise ValueError("voting.max_ocr_crops_per_track must be >= 1.")

    d = cfg["dashboard"]
    retention_days = float(d.get("crop_retention_days", 7))
    if retention_days <= 0:
        raise ValueError("dashboard.crop_retention_days must be > 0.")

    return cfg


def load_and_validate_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return validate_config(cfg)
