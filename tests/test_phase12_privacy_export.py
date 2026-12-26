"""TDD tests for Phase 12: privacy-safe public export, redaction, opaque IDs & sentinel checks."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import yaml
from fastapi import HTTPException

import app as app_mod
import server as server_mod
from src.detector import PlateDetection, VehicleDetection
from src.storage import EventStore
from src.voting import MultiFrameVoter


def test_save_event_row_uses_opaque_filename_and_prevents_collisions(tmp_path: Path) -> None:
    sentinel = "MH12XY9876"
    voter = MultiFrameVoter(min_reads_to_lock=1, min_plate_width=0, min_sharpness=0.0, min_frame_gap=0)
    crop = np.full((30, 100, 3), 220, dtype=np.uint8)
    st = voter.add_observation(1, "CAR", 1, sentinel, 0.96, crop=crop)
    assert st.voted_text == sentinel

    crops_dir = tmp_path / "crops"
    events: list[dict] = []
    row1 = app_mod.save_event_row(
        st,
        1.5,
        events,
        crops_dir,
        run_id="run_abc123",
        event_id="evt_000001",
    )
    assert sentinel not in row1["crop_path"]
    assert Path(row1["crop_path"]).name == "run_abc123_evt_000001.jpg"
    assert Path(row1["crop_path"]).exists()

    # Second write with same run_id + event_id MUST fail rather than silently overwriting
    with pytest.raises(FileExistsError):
        app_mod.save_event_row(
            st,
            2.0,
            events,
            crops_dir,
            run_id="run_abc123",
            event_id="evt_000001",
        )


def test_server_rejects_url_query_token_and_accepts_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "SECRET_TOKEN_999"
    monkeypatch.setenv("ANPR_API_TOKEN", secret)

    # Header credential works
    server_mod.verify_api_token(authorization=f"Bearer {secret}", token=None)

    # URL query token MUST be rejected so credentials never leak in URLs/logs/videos
    with pytest.raises(HTTPException) as exc_info:
        server_mod.verify_api_token(authorization=None, token=secret)
    assert exc_info.value.status_code == 401


def test_storage_purge_old_events_across_restarts(tmp_path: Path) -> None:
    db = tmp_path / "events.db"
    store = EventStore(db)
    base = {
        "run_id": "r1",
        "track_id": 1,
        "vehicle_type": "CAR",
        "status": "LOCKED",
        "plate_text": "MH12XY9876",
        "plate_formatted": "MH 12 XY 9876",
        "plate_category": "PRIVATE",
        "format_type": "STANDARD",
        "is_valid_indian": True,
        "confidence": 0.95,
        "reads": 2,
        "timestamp_sec": 1.0,
        "crop_path": "",
    }
    store.insert_event(base)
    deleted = store.purge_old_events(retention_days=7, now=10_000_000_000.0)
    assert deleted == 1
    assert store.list_events() == []


def test_public_export_authorization_gate_and_reference_recording_blocked() -> None:
    from src.public_export import verify_public_export_authorization

    # Reference recording is NEVER allowed
    with pytest.raises(ValueError, match="reference"):
        verify_public_export_authorization(
            {
                "analysis_authorized": True,
                "public_distribution_authorized": True,
                "is_reference_recording": True,
            }
        )
    # Missing public distribution permission fails fast
    with pytest.raises(ValueError, match="public_distribution_authorized"):
        verify_public_export_authorization(
            {
                "analysis_authorized": True,
                "public_distribution_authorized": False,
                "is_reference_recording": False,
            }
        )
    # Fully authorized passes
    assert verify_public_export_authorization(
        {
            "analysis_authorized": True,
            "public_distribution_authorized": True,
            "is_reference_recording": False,
        }
    ) is True


def test_whole_frame_redaction_masks_non_cleared_plates_and_faces_and_fails_closed() -> None:
    from src.public_export import apply_redaction_masks

    frame = np.full((240, 320, 3), 255, dtype=np.uint8)
    regions = [
        {"id": "p_distant", "kind": "plate", "bbox": [10, 10, 60, 30], "cleared": False},
        {"id": "face_1", "kind": "face", "bbox": [100, 20, 140, 70], "cleared": False},
        {"id": "p_cleared", "kind": "plate", "bbox": [200, 150, 280, 190], "cleared": True},
    ]
    redacted = apply_redaction_masks(frame, regions, frame_review_complete=True)
    # Non-cleared plate and face MUST be irreversibly masked (no white pixels preserved)
    assert np.all(redacted[10:30, 10:60] != 255)
    assert np.all(redacted[20:70, 100:140] != 255)
    # Explicitly cleared subject stays visible
    assert np.all(redacted[150:190, 200:280] == 255)

    # Uncertain/unreviewed frame MUST fail closed as publication blocker
    with pytest.raises(ValueError, match="publication blocker"):
        apply_redaction_masks(frame, regions, frame_review_complete=False)


def test_public_export_mode_hides_sentinel_from_all_public_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.public_export import build_public_release_checklist, scan_for_sentinel_leaks

    sentinel = "MH12XY9876"
    formatted_sentinel = "MH 12 XY 9876"

    clip = tmp_path / "authorized_clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(4):
        frame = np.full((240, 320, 3), 200, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["dashboard"]["sqlite_db"] = str(tmp_path / "pub_events.db")
    cfg["dashboard"]["save_crops_dir"] = str(tmp_path / "pub_crops")
    cfg["dashboard"]["save_log_csv"] = str(tmp_path / "pub_detections.csv")
    cfg["dashboard"]["save_log_json"] = str(tmp_path / "pub_detections.json")
    cfg["voting"]["min_reads_to_lock"] = 2
    cfg["voting"]["min_sharpness"] = 0.0
    cfg["voting"]["min_frame_gap"] = 0
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    fake_det = MagicMock()
    veh = VehicleDetection(track_id=42, bbox=(40, 120, 280, 235), cls_id=2, label="CAR", conf=0.92)
    plate = PlateDetection(bbox=(100, 170, 220, 205), conf=0.90, source="yolo", cls_name="plate_one_line")
    fake_det.detect_and_track_vehicles.return_value = [veh]
    fake_det.detect_and_assign_plates.return_value = {42: plate}

    fake_ocr = MagicMock()
    fake_ocr.engine_label = "MOCK OCR"
    fake_ocr.backend_name = "mock"
    fake_ocr.read_plate.return_value = (sentinel, 0.96)

    monkeypatch.setattr(app_mod, "VehicleAndPlateDetector", lambda **kw: fake_det)
    monkeypatch.setattr(app_mod, "PlateOCREngine", lambda **kw: fake_ocr)

    out_mp4 = tmp_path / "public_safe.mp4"
    summary = app_mod.run_pipeline(
        source=str(clip),
        config_path=str(cfg_path),
        output_path=str(out_mp4),
        run_id="pub_run01",
        public_export=True,
        authorization={
            "analysis_authorized": True,
            "public_distribution_authorized": True,
            "is_reference_recording": False,
        },
        frame_review_complete=True,
    )
    assert summary["public_export"] is True
    assert out_mp4.exists()
    # Raw crops MUST NOT be persisted in public export mode
    assert not (tmp_path / "pub_crops").exists() or list((tmp_path / "pub_crops").iterdir()) == []

    # Verify sentinel does NOT appear anywhere in public JSON, CSV, DB, filenames, or summary
    pub_json = tmp_path / "pub_detections.json"
    pub_csv = tmp_path / "pub_detections.csv"
    leaks = scan_for_sentinel_leaks(
        paths=[pub_json, pub_csv, out_mp4],
        sentinels=[sentinel, formatted_sentinel],
    )
    assert leaks == []

    records = json.loads(pub_json.read_text(encoding="utf-8"))
    assert len(records) == 1
    assert records[0]["plate_text"] == "LOCKED_MASKED"
    assert records[0]["track_alias"].startswith("veh_")
    assert sentinel not in json.dumps(records)
    assert sentinel not in json.dumps(summary)

    # SQLite DB rows must also exclude the sentinel in public export mode
    store = EventStore(tmp_path / "pub_events.db")
    db_rows = store.list_events(run_id="pub_run01")
    assert len(db_rows) == 1
    assert sentinel not in json.dumps(db_rows)

    checklist = build_public_release_checklist(
        candidate_assets=[str(out_mp4.name)],
        blocked_frames=[],
        sentinel_leaks=leaks,
    )
    assert checklist["release_ready"] is True
    assert checklist["candidate_assets"] == [out_mp4.name]
