"""TDD tests for Phase 11: pipeline correctness, PTS/wall timing, run_id isolation & ONNX guard."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import yaml

import app as app_mod
from src.detector import PlateDetection, VehicleDetection
from src.storage import EventStore
from src.stream import ResilientVideoCapture


def _make_clip(path: Path, frames: int = 8, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(frames):
        frame = np.full((240, 320, 3), 100 + i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _make_cfg(tmp_path: Path) -> Path:
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["dashboard"]["sqlite_db"] = str(tmp_path / "events.db")
    cfg["dashboard"]["save_crops_dir"] = str(tmp_path / "crops")
    cfg["dashboard"]["save_log_csv"] = str(tmp_path / "detections.csv")
    cfg["dashboard"]["save_log_json"] = str(tmp_path / "detections.json")
    cfg["voting"]["min_reads_to_lock"] = 2
    cfg["voting"]["min_sharpness"] = 0.0
    cfg["voting"]["min_frame_gap"] = 0
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def _mock_engines(monkeypatch: pytest.MonkeyPatch, plate_text: str = "MH12DE1433", conf: float = 0.96) -> None:
    fake_det = MagicMock()
    veh = VehicleDetection(track_id=10, bbox=(40, 120, 280, 235), cls_id=2, label="CAR", conf=0.92)
    plate = PlateDetection(bbox=(100, 170, 220, 205), conf=0.90, source="yolo", cls_name="plate_one_line")
    fake_det.detect_and_track_vehicles.return_value = [veh]
    fake_det.detect_and_assign_plates.return_value = {10: plate}

    fake_ocr = MagicMock()
    fake_ocr.engine_label = "MOCK OCR"
    fake_ocr.backend_name = "mock"
    fake_ocr.read_plate.return_value = (plate_text, conf)

    monkeypatch.setattr(app_mod, "VehicleAndPlateDetector", lambda **kw: fake_det)
    monkeypatch.setattr(app_mod, "PlateOCREngine", lambda **kw: fake_ocr)


def test_max_frames_exact_count_and_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = _make_clip(tmp_path / "clip.mp4", frames=8, fps=10.0)
    cfg = _make_cfg(tmp_path)
    _mock_engines(monkeypatch)

    s3 = app_mod.run_pipeline(source=str(clip), config_path=str(cfg), max_frames=3, run_id="r3")
    assert s3["frames_processed"] == 3

    s0 = app_mod.run_pipeline(source=str(clip), config_path=str(cfg), max_frames=0, run_id="r0")
    assert s0["frames_processed"] == 0
    assert s0["total_events"] == 0


def test_videowriter_failure_raises_runtime_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = _make_clip(tmp_path / "clip.mp4", frames=3, fps=10.0)
    cfg = _make_cfg(tmp_path)
    _mock_engines(monkeypatch)

    bad_writer = MagicMock()
    bad_writer.isOpened.return_value = False
    monkeypatch.setattr(app_mod.cv2, "VideoWriter", lambda *a, **kw: bad_writer)

    with pytest.raises(RuntimeError, match="VideoWriter"):
        app_mod.run_pipeline(
            source=str(clip),
            config_path=str(cfg),
            output_path=str(tmp_path / "bad.mp4"),
            run_id="r_bad_writer",
        )


def test_event_store_run_id_isolation_prevents_stale_contamination(tmp_path: Path) -> None:
    db = tmp_path / "events.db"
    store = EventStore(db)
    base = {
        "track_id": 1,
        "vehicle_type": "CAR",
        "status": "LOCKED",
        "plate_text": "MH12DE1433",
        "plate_formatted": "MH 12 DE 1433",
        "plate_category": "PRIVATE",
        "format_type": "STANDARD",
        "is_valid_indian": True,
        "confidence": 0.95,
        "reads": 3,
        "timestamp_sec": 1.0,
        "crop_path": "",
    }
    store.insert_event({**base, "run_id": "run_old"})
    store.insert_event({**base, "run_id": "run_new", "plate_text": "DL3CAB1234", "plate_formatted": "DL 3C AB 1234"})

    rows_new = store.list_events(run_id="run_new")
    assert len(rows_new) == 1
    assert rows_new[0]["plate_text"] == "DL3CAB1234"
    assert rows_new[0]["run_id"] == "run_new"


def test_stream_pts_for_recorded_and_reconnect_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    # Recorded capture returns presentation timestamp from CAP_PROP_POS_MSEC
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.get.side_effect = lambda prop: 25.0 if prop == cv2.CAP_PROP_FPS else (1200.0 if prop == cv2.CAP_PROP_POS_MSEC else 0.0)
    fake_cap.read.return_value = (True, np.zeros((10, 10, 3), dtype=np.uint8))
    monkeypatch.setattr("src.stream.cv2.VideoCapture", lambda *a, **kw: fake_cap)

    rec = ResilientVideoCapture("recorded.mp4")
    ok, _frame = rec.read()
    assert ok is True
    assert rec.last_timestamp_sec == pytest.approx(1.2)
    assert rec.is_live is False

    # Live disconnect -> reconnect succeeds and tracks reconnect_count + dropped_frames
    calls = {"n": 0}
    live_cap1 = MagicMock()
    live_cap1.isOpened.return_value = True
    live_cap1.get.return_value = 30.0
    live_cap1.grab.return_value = True
    live_cap1.read.return_value = (False, None)

    live_cap2 = MagicMock()
    live_cap2.isOpened.return_value = True
    live_cap2.get.return_value = 30.0
    live_cap2.grab.return_value = True
    live_cap2.read.return_value = (True, np.zeros((10, 10, 3), dtype=np.uint8))

    def _open_seq(*_a, **_kw):
        calls["n"] += 1
        return live_cap1 if calls["n"] == 1 else live_cap2

    monkeypatch.setattr("src.stream.cv2.VideoCapture", _open_seq)
    live = ResilientVideoCapture("rtsp://cam/stream", drop_stale_grabs=2, sleep_fn=lambda _s: None)
    ok2, _f2 = live.read()
    assert ok2 is True
    assert live.reconnect_count == 1
    assert live.dropped_frames >= 2


def test_empty_file_and_active_track_exit_reconcile_counters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)
    _mock_engines(monkeypatch, plate_text="ZZ99XX1", conf=0.80)  # invalid -> REVIEW at EOF

    # Empty capture (0 frames)
    orig_cap = cv2.VideoCapture
    empty_cap = MagicMock()
    empty_cap.isOpened.return_value = True
    empty_cap.get.return_value = 10.0
    empty_cap.read.return_value = (False, None)
    monkeypatch.setattr("src.stream.cv2.VideoCapture", lambda *a, **kw: empty_cap)

    s_empty = app_mod.run_pipeline(source="empty.mp4", config_path=str(cfg), run_id="r_empty")
    assert s_empty["frames_processed"] == 0
    assert s_empty["plates_read"] == 0
    assert s_empty["review_count"] == 0
    assert s_empty["no_read"] == 0
    assert s_empty["total_events"] == 0

    # Active track closed on exit (REVIEW) reconciled in summary and DB
    clip = _make_clip(tmp_path / "rev.mp4", frames=4, fps=10.0)
    monkeypatch.setattr("src.stream.cv2.VideoCapture", orig_cap)
    s_rev = app_mod.run_pipeline(source=str(clip), config_path=str(cfg), run_id="r_rev")
    assert s_rev["plates_read"] == 0
    assert s_rev["review_count"] == 1
    assert s_rev["total_events"] == 1
    assert s_rev["source_mode"] == "recorded_replay"


def test_pipeline_timing_export_contains_all_stages_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = _make_clip(tmp_path / "timed.mp4", frames=6, fps=15.0)
    cfg = _make_cfg(tmp_path)
    _mock_engines(monkeypatch)
    timing_path = tmp_path / "timing.json"

    summary = app_mod.run_pipeline(
        source=str(clip),
        config_path=str(cfg),
        output_path=str(tmp_path / "out.mp4"),
        run_id="r_timed",
        warmup_frames=1,
        timing_json_path=str(timing_path),
    )
    assert timing_path.exists()
    data = json.loads(timing_path.read_text(encoding="utf-8"))
    assert data["run_id"] == "r_timed"
    assert data["source_mode"] == "recorded_replay"
    assert data["warmup_frames"] == 1
    assert data["input_resolution"] == [320, 240]
    assert "wall_clock_sec" in data
    expected_stages = {"decode", "detect", "associate", "preprocess", "ocr", "vote", "render", "db", "encode", "total"}
    assert expected_stages.issubset(set(data["stage_latencies_ms"].keys()))
    assert len(data["stage_latencies_ms"]["total"]) == 5  # 6 frames - 1 warmup
    assert summary["run_id"] == "r_timed"
    assert summary["timing_json"] == str(timing_path)


def test_track_id_reuse_creates_distinct_instances_and_onnx_equivalence_guard() -> None:
    from tools.phase11_validation import compare_onnx_to_native, generate_phase11_status_report

    # Track ID reuse across closed/reopened track
    rec = app_mod.TrackGeometryRecorder(video_id="vidA", run_id="r1")
    rec.record(track_id=5, frame_idx=1, time_sec=0.1, bbox=(0, 0, 10, 10))
    first = rec.close(track_id=5)
    rec.record(track_id=5, frame_idx=50, time_sec=5.0, bbox=(20, 20, 40, 40))
    second = rec.close(track_id=5)
    assert first is not None and second is not None
    assert first["track_instance"] != second["track_instance"]

    # Divergent ONNX vs native outputs MUST block speedup claim
    div = compare_onnx_to_native(
        native_outputs=[{"text": "MH12DE1433", "conf": 0.95}],
        onnx_outputs=[{"text": "MH12OE1433", "conf": 0.92}],
        native_ms=[10.0],
        onnx_ms=[4.0],
    )
    assert div["equivalent"] is False
    assert div["speedup_valid"] is False

    eq = compare_onnx_to_native(
        native_outputs=[{"text": "MH12DE1433", "conf": 0.95}],
        onnx_outputs=[{"text": "MH12DE1433", "conf": 0.94}],
        native_ms=[10.0],
        onnx_ms=[5.0],
    )
    assert eq["equivalent"] is True
    assert eq["speedup_valid"] is True
    assert eq["speedup_ratio"] == pytest.approx(2.0)

    # Status report with missing real inputs displays NOT MEASURED and separates buckets
    report = generate_phase11_status_report(
        observed_results=[],
        blocked_runs=[{"name": "real_replay", "reason": "no authorized footage or weights"}],
        debug_runs=[],
        planned_work=["validation ablation"],
    )
    assert report["status"] == "NOT MEASURED"
    assert {"observed_results", "blocked_runs", "debug_runs", "planned_work"}.issubset(report)
    assert time.time() > 0
