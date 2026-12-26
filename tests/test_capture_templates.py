"""Verify Phase 03 capture manifest templates contain required governance & label columns."""

from __future__ import annotations

import csv
from pathlib import Path

TEMPLATES_DIR = Path("docs/templates")


def _read_header(path: Path) -> list[str]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1, f"Template {path} must contain header row only (no real/mock data)."
    return rows[0]


def test_vehicle_dataset_manifest_template() -> None:
    cols = _read_header(TEMPLATES_DIR / "vehicle-dataset-manifest.template.csv")
    for req in (
        "video_id",
        "camera_id",
        "frame_idx",
        "split",
        "session_id",
        "vehicle_class",
        "x1",
        "y1",
        "x2",
        "y2",
        "day_or_night",
        "processing_consent",
        "retention_until",
    ):
        assert req in cols


def test_plate_ocr_manifest_template() -> None:
    cols = _read_header(TEMPLATES_DIR / "plate-ocr-manifest.template.csv")
    for req in (
        "video_id",
        "camera_id",
        "frame_idx",
        "track_id",
        "split",
        "session_id",
        "repass_flag",
        "repass_of_plate_hash",
        "plate_width_px",
        "plate_layout",
        "plate_text",
        "readable",
        "confirmed_by",
        "processing_consent",
        "retention_until",
    ):
        assert req in cols


def test_e2e_video_manifest_template() -> None:
    cols = _read_header(TEMPLATES_DIR / "e2e-video-manifest.template.csv")
    for req in (
        "video_id",
        "camera_id",
        "split",
        "session_id",
        "vehicle_id",
        "first_frame",
        "last_frame",
        "plate_text",
        "plate_width_px",
        "one_or_two_line",
        "day_or_night",
        "readable",
        "repass_flag",
        "processing_consent",
        "public_display_consent",
        "demo_authorized",
        "retention_until",
    ):
        assert req in cols
