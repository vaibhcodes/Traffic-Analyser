"""Unit tests for Indian Number Plate ANPR logic."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from src.detector import VehicleAndPlateDetector
from src.indian_plates import (
    clean_plate_text,
    format_indian_plate,
    validate_and_correct_indian_plate,
)
from src.ocr_engine import PlateOCREngine
from src.preprocess import (
    classify_indian_plate_color,
    enhance_plate_crop,
    is_two_line_plate,
    split_two_line_plate,
)
from src.voting import MultiFrameVoter


# ---------------------------------------------------------------------------
# src/indian_plates.py
# ---------------------------------------------------------------------------
def test_standard_valid_indian_plates() -> None:
    for raw, norm, fmt, state in [
        ("MH 12 DE 1433", "MH12DE1433", "MH 12 DE 1433", "MH"),
        ("IND DL01AB1234", "DL01AB1234", "DL 01 AB 1234", "DL"),
        ("ka-03-mg-2345", "KA03MG2345", "KA 03 MG 2345", "KA"),
        ("UP16C4521", "UP16C4521", "UP 16 C 4521", "UP"),
        ("TS09UB1234", "TS09UB1234", "TS 09 UB 1234", "TS"),
        ("TG07XY9999", "TG07XY9999", "TG 07 XY 9999", "TG"),
    ]:
        res = validate_and_correct_indian_plate(raw)
        assert res.is_valid, f"Expected valid for {raw}"
        assert res.normalized == norm
        assert res.formatted == fmt
        assert res.state_code == state
        assert res.format_type == "STANDARD"
        assert res.raw == raw
        assert res.edits_made == 0


def test_delhi_one_and_two_digit_districts() -> None:
    for raw, norm, fmt in [
        ("DL3CAB1234", "DL3CAB1234", "DL 3 CAB 1234"),
        ("DL1CAB1234", "DL1CAB1234", "DL 1 CAB 1234"),
        ("DL01AB1234", "DL01AB1234", "DL 01 AB 1234"),
        ("DL 8C AA 0001", "DL8CAA0001", "DL 8 CAA 0001"),
    ]:
        res = validate_and_correct_indian_plate(raw)
        assert res.is_valid, f"Expected Delhi plate {raw} to validate, got {res}"
        assert res.normalized == norm
        assert res.formatted == fmt
        assert res.state_code == "DL"


def test_ocr_confusion_correction_no_i_or_o_in_series() -> None:
    cases = [
        ("M412DE1433", "MH12DE1433"),   # M4 -> MH state recovery
        ("DL01A81234", "DL01AB1234"),   # 8 -> B in series
        ("MH120E1433", "MH12DE1433"),   # 0 -> D in series (NEVER O!)
        ("KAO3MG234S", "KA03MG2345"),   # O -> 0 in RTO, S -> 5 in digits
        ("HR26DK83B7", "HR26DK8387"),   # B -> 8 in trailing digits
        ("0D02AB1234", "OD02AB1234"),   # 0D -> OD state recovery
    ]
    for noisy, expected in cases:
        res = validate_and_correct_indian_plate(noisy)
        assert res.is_valid, f"Expected valid after correction for {noisy}, got {res}"
        assert res.normalized == expected, f"{noisy}: expected {expected}, got {res.normalized}"
        assert res.raw == noisy
        assert 1 <= res.edits_made <= 2

    # Explicit I or O in series slot must not validate as a standard plate
    assert not validate_and_correct_indian_plate("MH12IO1433").is_valid
    assert not validate_and_correct_indian_plate("MH12OE1433").is_valid


def test_requires_four_trailing_digits_by_default() -> None:
    res_trunc = validate_and_correct_indian_plate("MH12DE1")
    assert not res_trunc.is_valid

    res_relaxed = validate_and_correct_indian_plate("MH12DE1", require_four_digits=False)
    assert res_relaxed.is_valid
    assert res_relaxed.normalized == "MH12DE1"


def test_max_two_corrections_enforced_and_raw_preserved() -> None:
    # 3 edits required: O->0 (RTO), 8->B (series), S->5 (digits)
    raw = "KAO3A8234S"
    res = validate_and_correct_indian_plate(raw)
    assert res.raw == raw
    assert res.edits_made >= 3
    assert not res.is_valid


def test_bharat_series_and_helpers() -> None:
    res = validate_and_correct_indian_plate("22 BH 1234 AA")
    assert res.is_valid
    assert res.format_type == "BHARAT_SERIES"
    assert res.formatted == "22 BH 1234 AA"

    res_noisy = validate_and_correct_indian_plate("228H12B4AA")
    assert res_noisy.is_valid
    assert res_noisy.normalized == "22BH1284AA"
    assert res_noisy.raw == "228H12B4AA"

    assert clean_plate_text("IND MH-12 DE 1433") == "MH12DE1433"
    assert format_indian_plate("GJ01AB1234") == "GJ 01 AB 1234"


# ---------------------------------------------------------------------------
# src/voting.py
# ---------------------------------------------------------------------------
def _make_textured_crop(h: int = 40, w: int = 120) -> np.ndarray:
    """Create a deterministic high-contrast checkerboard-striped crop with high Laplacian variance."""
    crop = np.full((h, w, 3), 240, dtype=np.uint8)
    crop[8 : h - 8, 10 : w - 10 : 6] = 20
    return crop


def test_invalid_indian_plate_never_locks_gets_review() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=2, lock_confidence=0.70, min_plate_width=0, min_sharpness=0.0)
    for f_idx in (1, 5, 9, 13):
        st = voter.add_observation(1, "CAR", f_idx, "ZZ99XX1", 0.95)
    assert st.status == "REVIEW"

    closed = voter.finalize_stale_tracks(frame_idx=100)
    assert len(closed) == 1
    assert closed[0].status == "REVIEW"
    assert 1 not in voter.tracks


def test_quality_gate_and_min_frame_gap() -> None:
    voter = MultiFrameVoter(
        min_reads_to_lock=3,
        lock_confidence=0.80,
        min_plate_width=80,
        min_sharpness=50.0,
        min_detector_conf=0.50,
        min_frame_gap=3,
    )
    good_crop = _make_textured_crop(40, 120)
    narrow_crop = _make_textured_crop(40, 40)
    flat_crop = np.full((40, 120, 3), 180, dtype=np.uint8)  # zero sharpness

    # Rejected by width, sharpness, and detector_conf
    voter.add_observation(2, "CAR", 1, "MH12DE1433", 0.95, crop=narrow_crop, detector_conf=0.90)
    voter.add_observation(2, "CAR", 2, "MH12DE1433", 0.95, crop=flat_crop, detector_conf=0.90)
    voter.add_observation(2, "CAR", 3, "MH12DE1433", 0.95, crop=good_crop, detector_conf=0.20)
    assert len(voter.tracks[2].observations) == 0

    # First counted read at frame 10
    voter.add_observation(2, "CAR", 10, "MH12DE1433", 0.95, crop=good_crop, detector_conf=0.90)
    assert len(voter.tracks[2].observations) == 1

    # Too close (frame 12 < 10 + 3) -> ignored for locking count
    voter.add_observation(2, "CAR", 12, "MH12DE1433", 0.95, crop=good_crop, detector_conf=0.90)
    assert len(voter.tracks[2].observations) == 1

    # Frame 13 and 16 pass spacing gate
    voter.add_observation(2, "CAR", 13, "MH12DE1433", 0.95, crop=good_crop, detector_conf=0.90)
    st = voter.add_observation(2, "CAR", 16, "MH12DE1433", 0.95, crop=good_crop, detector_conf=0.90)
    assert len(st.observations) == 3
    assert st.status == "LOCKED"


def test_edit_distance_alignment_for_different_length_reads() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.75, min_plate_width=0, min_sharpness=0.0)
    # Mix of 10-char and 9-char / 11-char reads with missing/extra chars
    voter.add_observation(5, "CAR", 1, "MH12DE1433", 0.85)
    voter.add_observation(5, "CAR", 2, "MH12DE143", 0.78)   # missing last '3'
    st = voter.add_observation(5, "CAR", 3, "MH12DE14333", 0.75)  # extra '3'
    assert st.voted_text == "MH12DE1433"
    assert st.status == "LOCKED"


def test_early_lock_updates_when_better_crop_arrives_and_closes_from_memory() -> None:
    voter = MultiFrameVoter(
        min_reads_to_lock=3,
        lock_confidence=0.75,
        min_plate_width=0,
        min_sharpness=0.0,
        missing_frames_to_close=10,
        better_crop_margin=0.05,
    )
    blurry_crop = np.full((32, 100, 3), 200, dtype=np.uint8)
    sharp_crop = _make_textured_crop(60, 180)

    # Early lock on slightly wrong valid plate from blurry crops
    voter.add_observation(9, "CAR", 1, "MH12DE1438", 0.78, crop=blurry_crop)
    voter.add_observation(9, "CAR", 2, "MH12DE1438", 0.78, crop=blurry_crop)
    st = voter.add_observation(9, "CAR", 3, "MH12DE1438", 0.78, crop=blurry_crop)
    assert st.status == "LOCKED"
    assert st.voted_text == "MH12DE1438"

    # Later a clearly better crop arrives with the true plate
    st = voter.add_observation(9, "CAR", 8, "MH12DE1433", 0.98, crop=sharp_crop)
    assert st.best_frame_text == "MH12DE1433"

    # Finalize on close -> chooses final value and frees track from memory
    closed = voter.finalize_stale_tracks(frame_idx=30)
    assert len(closed) == 1
    assert closed[0].status == "LOCKED"
    assert 9 not in voter.tracks


def test_multi_frame_voting_recovers_consensus() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.80, min_plate_width=0, min_sharpness=0.0)
    st = voter.add_observation(7, "CAR", 1, "MH12DE1438", 0.72)
    assert st.status == "READING"
    st = voter.add_observation(7, "CAR", 2, "MH120E1433", 0.70)  # 0->D gives exact MH12DE1433
    assert st.status == "READING"
    st = voter.add_observation(7, "CAR", 3, "MH12DE1433", 0.91)
    assert st.voted_text == "MH12DE1433"
    assert st.status == "LOCKED"


# ---------------------------------------------------------------------------
# src/ocr_engine.py
# ---------------------------------------------------------------------------
def test_ocr_engine_passes_model_name_and_dir_and_prints(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    captured: dict = {}

    class FakeTextRecognition:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def predict(self, input):
            return [{"rec_text": "MH12DE1433", "rec_score": 0.97}]

    fake_mod = types.ModuleType("paddleocr")
    fake_mod.TextRecognition = FakeTextRecognition  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", fake_mod)

    engine = PlateOCREngine(
        backend="paddleocr",
        paddle_model_name="PP-OCRv5_mobile_rec",
        paddle_rec_model_dir="models/indian_plate_rec",
    )
    assert captured == {
        "model_name": "PP-OCRv5_mobile_rec",
        "model_dir": "models/indian_plate_rec",
    }
    out = capsys.readouterr().out
    assert "paddleocr" in out.lower()
    assert "PP-OCRv5_mobile_rec" in out
    assert engine.backend_name == "paddleocr"


def test_ocr_engine_fails_fast_without_silent_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenTextRecognition:
        def __init__(self, **kwargs):
            raise RuntimeError("boom: missing inference.pdiparams")

    fake_mod = types.ModuleType("paddleocr")
    fake_mod.TextRecognition = BrokenTextRecognition  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", fake_mod)

    with pytest.raises(RuntimeError, match="missing inference.pdiparams"):
        PlateOCREngine(
            backend="paddleocr",
            paddle_model_name="PP-OCRv5_mobile_rec",
            paddle_rec_model_dir="models/nonexistent",
        )


# ---------------------------------------------------------------------------
# src/preprocess.py & config.yaml
# ---------------------------------------------------------------------------
def test_preprocess_defaults_off_and_config_matches() -> None:
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    pre = cfg["preprocessing"]
    assert pre["apply_denoise"] is False
    assert pre["apply_clahe"] is False
    assert pre["apply_sharpen"] is False
    assert pre["two_line_aspect_ratio"] == pytest.approx(0.38, abs=0.02)

    # Calling enhance_plate_crop with defaults must not alter pixels when h >= target_height
    img = np.arange(64 * 180 * 3, dtype=np.uint8).reshape((64, 180, 3))
    out = enhance_plate_crop(img)
    assert np.array_equal(out, img)


def test_two_line_plate_real_indian_dimensions() -> None:
    two_line_200x100 = np.full((100, 200, 3), 240, dtype=np.uint8)  # h/w = 0.50
    single_line_500x120 = np.full((120, 500, 3), 240, dtype=np.uint8)  # h/w = 0.24
    assert is_two_line_plate(two_line_200x100) is True
    assert is_two_line_plate(single_line_500x120) is False

    top, bottom = split_two_line_plate(two_line_200x100)
    assert top.shape[0] > 0 and bottom.shape[0] > 0


def test_plate_color_classification_temp_vs_trade_cert() -> None:
    # Private: white
    assert classify_indian_plate_color(np.full((50, 160, 3), (240, 240, 240), dtype=np.uint8)) == "PRIVATE"
    # Commercial: yellow bg + black text
    comm = np.full((50, 160, 3), (20, 220, 245), dtype=np.uint8)
    comm[15:35, 30:130:8] = (15, 15, 15)
    assert classify_indian_plate_color(comm) == "COMMERCIAL"
    # Temporary: yellow bg + red text
    temp = np.full((50, 160, 3), (20, 220, 245), dtype=np.uint8)
    temp[14:36, 28:132] = (20, 25, 220)
    assert classify_indian_plate_color(temp) == "TEMP"
    # Trade certificate: red bg + white text
    trade = np.full((50, 160, 3), (25, 25, 220), dtype=np.uint8)
    trade[18:32, 35:125:6] = (245, 245, 245)
    assert classify_indian_plate_color(trade) == "TRADE_CERT"
    # EV: green
    assert classify_indian_plate_color(np.full((50, 160, 3), (50, 180, 40), dtype=np.uint8)) == "EV"
    # Rental: black
    assert classify_indian_plate_color(np.full((50, 160, 3), (25, 25, 25), dtype=np.uint8)) == "RENTAL"


# ---------------------------------------------------------------------------
# src/detector.py
# ---------------------------------------------------------------------------
def test_detector_fails_when_plate_model_missing_without_debug_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = MagicMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)

    with pytest.raises(FileNotFoundError, match="plate"):
        VehicleAndPlateDetector(
            vehicle_model_path="yolo11n.pt",
            plate_model_path="models/does_not_exist.pt",
            debug_heuristic=False,
        )


def test_detector_fails_when_tracking_fails_or_missing_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = MagicMock()
    fake_model.track.side_effect = RuntimeError("tracker exploded")

    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = MagicMock(return_value=fake_model)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)

    det = VehicleAndPlateDetector(
        vehicle_model_path="yolo11n.pt",
        plate_model_path=None,
        debug_heuristic=True,
    )
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="tracker exploded"):
        det.detect_and_track_vehicles(frame)
    fake_model.predict.assert_not_called()

    # Now track succeeds but returns boxes with id=None -> must fail, not invent IDs
    fake_res = MagicMock()
    fake_res.boxes = MagicMock()
    fake_res.boxes.__len__.return_value = 1
    fake_res.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[10, 10, 100, 100]])
    fake_res.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.9])
    fake_res.boxes.cls.cpu.return_value.numpy.return_value = np.array([2])
    fake_res.boxes.id = None
    fake_model.track.side_effect = None
    fake_model.track.return_value = [fake_res]

    with pytest.raises(RuntimeError, match="track ID"):
        det.detect_and_track_vehicles(frame)
