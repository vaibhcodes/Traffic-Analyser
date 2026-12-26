"""TDD tests for Phase 14: two-pass causal demo renderer, VFR resampling & contact sheet."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest


def _make_clip(path: Path, frames: int = 12, fps: float = 12.0, size: tuple[int, int] = (320, 180)) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 80 + (i * 10) % 120, dtype=np.uint8)
        w.write(frame)
    w.release()
    return path


def test_vfr_resampling_and_causal_no_future_leakage() -> None:
    from tools.render_demo import events_available_at, resample_vfr_schedule

    # Variable frame-rate timestamps: 0.0, 0.05, 0.12, 0.25
    src_ts = [0.0, 0.05, 0.12, 0.25]
    schedule = resample_vfr_schedule(src_ts, start_sec=0.0, end_sec=0.20, target_fps=10.0)
    # Output times: 0.0 -> idx 0, 0.1 -> idx 1 (NOT future idx 2 at 0.12!), 0.2 -> idx 2 (NOT idx 3 at 0.25!)
    assert [src_idx for _t, src_idx in schedule] == [0, 1, 2]

    evs = [
        {"run_id": "r1", "event_id": "e1", "timestamp_sec": 0.5, "status": "LOCKED"},
        {"run_id": "r1", "event_id": "e2", "timestamp_sec": 1.2, "status": "REVIEW"},
        {"run_id": "other", "event_id": "e3", "timestamp_sec": 0.1, "status": "LOCKED"},
    ]
    avail = events_available_at(evs, t_sec=0.8, run_id="r1")
    assert [e["event_id"] for e in avail] == ["e1"]


def test_reconcile_trace_counts_dedupes_and_filters_run_id() -> None:
    from tools.render_demo import reconcile_trace_counts

    evs = [
        {"run_id": "r1", "event_id": "e1", "status": "LOCKED"},
        {"run_id": "r1", "event_id": "e1", "status": "LOCKED"},  # duplicate must be counted once
        {"run_id": "r1", "event_id": "e2", "status": "REVIEW"},
        {"run_id": "r1", "event_id": "e3", "status": "NO_READ"},
        {"run_id": "stale_run", "event_id": "e9", "status": "LOCKED"},
    ]
    counts = reconcile_trace_counts(evs, run_id="r1")
    assert counts == {"locked": 1, "review": 1, "no_read": 1, "total": 3}


def test_pass_b_refuses_unauthorized_or_mismatched_source_hash(tmp_path: Path) -> None:
    from tools.render_demo import compute_source_sha256, render_dashboard_from_trace

    clip = _make_clip(tmp_path / "clip.mp4")
    bad_trace = {
        "run_id": "r1",
        "source_sha256": "0" * 64,
        "authorization": {
            "analysis_authorized": True,
            "public_distribution_authorized": True,
            "is_reference_recording": False,
        },
        "frame_review_complete": True,
        "frame_timestamps_sec": [0.0],
        "events": [],
        "masks_by_frame": {},
    }
    with pytest.raises(ValueError, match="hash mismatch"):
        render_dashboard_from_trace(
            source_path=clip,
            trace=bad_trace,
            out_mp4=tmp_path / "out.mp4",
        )

    good_sha = compute_source_sha256(clip)
    bad_trace["source_sha256"] = good_sha
    bad_trace["authorization"]["public_distribution_authorized"] = False
    with pytest.raises(ValueError, match="public_distribution_authorized"):
        render_dashboard_from_trace(
            source_path=clip,
            trace=bad_trace,
            out_mp4=tmp_path / "out.mp4",
        )


def test_pass_b_short_cut_does_not_loop_and_builds_contact_sheet(tmp_path: Path) -> None:
    from tools.render_demo import (
        TARGET_FRAME_COUNT,
        build_contact_sheet,
        compute_source_sha256,
        render_dashboard_from_trace,
    )

    assert TARGET_FRAME_COUNT == 1486  # 49.53s * 30 fps

    clip = _make_clip(tmp_path / "short.mp4", frames=15, fps=15.0)
    sha = compute_source_sha256(clip)
    trace = {
        "run_id": "r_short",
        "source_sha256": sha,
        "authorization": {
            "analysis_authorized": True,
            "public_distribution_authorized": True,
            "is_reference_recording": False,
        },
        "frame_review_complete": True,
        "engine_label": "TEST FIXTURE",
        "zone_rect_norm": [0.05, 0.65, 0.95, 0.95],
        "frame_timestamps_sec": [i / 15.0 for i in range(15)],
        "events": [
            {
                "run_id": "r_short",
                "event_id": "evt_1",
                "track_id": 1,
                "vehicle_type": "CAR",
                "status": "LOCKED",
                "plate_text": "LOCKED_MASKED",
                "plate_formatted": "LOCKED_MASKED",
                "plate_category": "REDACTED",
                "format_type": "REDACTED",
                "confidence": 0.92,
                "reads": 3,
                "timestamp_sec": 0.4,
            }
        ],
        "masks_by_frame": {
            str(i): [{"id": "m1", "kind": "plate", "bbox": [40, 120, 120, 150], "cleared": False}]
            for i in range(15)
        },
    }

    out_mp4 = tmp_path / "short_pub.mp4"
    meta = render_dashboard_from_trace(
        source_path=clip,
        trace=trace,
        out_mp4=out_mp4,
        target_fps=30.0,
        crf=18,
    )
    assert out_mp4.exists()
    assert meta["short_cut"] is True
    assert meta["frames_written"] < TARGET_FRAME_COUNT  # never looped to fill 49.53s
    assert meta["width"] == 1920 and meta["height"] == 1080
    assert meta["reconciled_counts"] == {"locked": 1, "review": 0, "no_read": 0, "total": 1}

    sheet_path = tmp_path / "contact_sheet.png"
    sheet_meta = build_contact_sheet(
        out_mp4,
        sheet_path,
        interval_sec=0.5,
        transition_frames=[12],
    )
    assert sheet_path.exists()
    assert sheet_meta["samples"] >= 2
    assert json.dumps(meta)  # JSON-serializable
