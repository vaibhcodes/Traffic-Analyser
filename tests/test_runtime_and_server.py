"""Tests for SQLite store, config validation, RTSP stream helpers, server security, dashboard & integration."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import yaml

import app as app_mod
import server as server_mod
from src.config import validate_config
from src.dashboard import ANPRDashboardRenderer
from src.detector import PlateDetection, VehicleDetection
from src.storage import EventStore, cleanup_old_crops
from src.stream import compute_backoff_seconds, is_live_source
from src.voting import MultiFrameVoter
from tools.draw_zone import save_camera_zone


def test_sqlite_event_store_and_crop_retention(tmp_path: Path) -> None:
    db = tmp_path / "events.db"
    store = EventStore(db)
    store.insert_event(
        {
            "track_id": 1,
            "vehicle_type": "CAR",
            "status": "LOCKED",
            "plate_text": "MH12DE1433",
            "plate_formatted": "MH 12 DE 1433",
            "plate_category": "PRIVATE",
            "format_type": "STANDARD",
            "is_valid_indian": True,
            "confidence": 0.94,
            "reads": 3,
            "timestamp_sec": 4.2,
            "crop_path": "",
        }
    )
    events = store.list_events()
    assert len(events) == 1
    assert events[0]["plate_text"] == "MH12DE1433"
    assert events[0]["is_valid_indian"] is True

    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    old_f = crops_dir / "old.jpg"
    new_f = crops_dir / "new.jpg"
    old_f.write_bytes(b"old")
    new_f.write_bytes(b"new")
    now = time.time()
    os.utime(old_f, (now - 10 * 86400, now - 10 * 86400))
    os.utime(new_f, (now, now))

    deleted = cleanup_old_crops(crops_dir, retention_days=7, now=now)
    assert deleted == 1
    assert not old_f.exists()
    assert new_f.exists()


def test_config_validation_and_zone_save(tmp_path: Path) -> None:
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert validate_config(cfg) is cfg

    bad_cfg = yaml.safe_load(yaml.safe_dump(cfg))
    bad_cfg["monitoring_zone"]["rect"] = [0.9, 0.2, 0.1, 0.8]
    with pytest.raises(ValueError, match="monitoring_zone.rect"):
        validate_config(bad_cfg)

    cfg_copy = tmp_path / "config.yaml"
    cfg_copy.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    save_camera_zone(cfg_copy, "cam01", [0.1, 0.6, 0.9, 0.95])
    reloaded = yaml.safe_load(cfg_copy.read_text(encoding="utf-8"))
    assert reloaded["monitoring_zone"]["cameras"]["cam01"] == [0.1, 0.6, 0.9, 0.95]


def test_live_source_detection_and_backoff() -> None:
    assert is_live_source("0") is True
    assert is_live_source(0) is True
    assert is_live_source("rtsp://user:pass@192.168.1.5:554/stream") is True
    assert is_live_source("videos/traffic.mp4") is False

    assert compute_backoff_seconds(0, initial_backoff=0.5, max_backoff=10.0) == pytest.approx(0.5)
    assert compute_backoff_seconds(1, initial_backoff=0.5, max_backoff=10.0) == pytest.approx(1.0)
    assert compute_backoff_seconds(10, initial_backoff=0.5, max_backoff=10.0) == pytest.approx(10.0)


def test_dashboard_live_badge_review_and_ind_only_when_validated() -> None:
    dash = ANPRDashboardRenderer()
    voter = MultiFrameVoter(min_reads_to_lock=2, min_plate_width=0, min_sharpness=0.0)
    st_rev = voter.add_observation(1, "AUTO", 1, "ZZ99XX1", 0.9)
    st_rev = voter.add_observation(1, "AUTO", 2, "ZZ99XX1", 0.9)
    assert st_rev.status == "REVIEW"
    dash.update_spotlight(st_rev)
    assert dash.spot_is_valid_indian is False
    dash.record_closed_track(st_rev, 1.0)
    assert dash.review_count == 1
    assert dash.plates_read_count == 0

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    out_file = dash.render(frame, [], voter.tracks, (10, 200, 630, 350), 0, 1.0, is_live=False)
    out_live = dash.render(frame, [], voter.tracks, (10, 200, 630, 350), 0, 1.0, is_live=True)
    assert out_file.shape == (1080, 1920, 3)
    assert not np.array_equal(out_file, out_live)  # LIVE vs FILE pill differs


def test_server_token_policy_and_xss_escaping() -> None:
    server_mod.check_token_policy("127.0.0.1", None)
    with pytest.raises(RuntimeError, match="ANPR_API_TOKEN"):
        server_mod.check_token_policy("0.0.0.0", None)
    server_mod.check_token_policy("0.0.0.0", "secret-token")

    assert "esc(" in server_mod.INDEX_HTML
    assert "REVIEW" in server_mod.INDEX_HTML
    assert "is_valid_indian" in server_mod.INDEX_HTML


def test_integration_short_synthetic_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a short 10-frame synthetic video clip
    clip_path = tmp_path / "synthetic_clip.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    for _ in range(10):
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        cv2.rectangle(frame, (220, 340), (420, 430), (240, 240, 240), -1)
        writer.write(frame)
    writer.release()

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

    # Mock detector & OCR engines so integration test runs cleanly without GPU/weights
    fake_det = MagicMock()
    veh = VehicleDetection(track_id=42, bbox=(180, 280, 460, 460), cls_id=2, label="CAR", conf=0.92)
    plate = PlateDetection(bbox=(240, 360, 400, 410), conf=0.90, source="yolo", cls_name="plate_one_line")
    fake_det.detect_and_track_vehicles.return_value = [veh]
    fake_det.detect_and_assign_plates.return_value = {42: plate}

    fake_ocr = MagicMock()
    fake_ocr.engine_label = "MOCK OCR"
    fake_ocr.backend_name = "mock"
    fake_ocr.read_plate.return_value = ("MH12DE1433", 0.96)

    monkeypatch.setattr(app_mod, "VehicleAndPlateDetector", lambda **kw: fake_det)
    monkeypatch.setattr(app_mod, "PlateOCREngine", lambda **kw: fake_ocr)

    out_mp4 = tmp_path / "out.mp4"
    summary = app_mod.run_pipeline(
        source=str(clip_path),
        config_path=str(cfg_path),
        output_path=str(out_mp4),
        device="cpu",
    )
    assert summary["frames_processed"] == 10
    assert summary["plates_read"] == 1
    assert out_mp4.exists()

    # Verify live SQLite event persisted immediately
    store = EventStore(tmp_path / "events.db")
    events = store.list_events()
    assert len(events) == 1
    assert events[0]["plate_text"] == "MH12DE1433"
    assert events[0]["status"] == "LOCKED"
    assert events[0]["is_valid_indian"] is True
