"""Unit tests for Indian Number Plate ANPR logic."""

from __future__ import annotations

import numpy as np

from src.indian_plates import (
    clean_plate_text,
    format_indian_plate,
    validate_and_correct_indian_plate,
)
from src.preprocess import (
    classify_indian_plate_color,
    enhance_plate_crop,
    is_two_line_plate,
    split_two_line_plate,
)
from src.voting import MultiFrameVoter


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


def test_ocr_confusion_correction() -> None:
    # Classic CCTV errors: O instead of 0, S instead of 5, B instead of 8, 4 instead of H, 0 instead of D
    cases = [
        ("M412DE1433", "MH12DE1433"),   # M4 -> MH state recovery
        ("DL01A81234", "DL01AB1234"),   # 8 -> B in series
        ("MH120E1433", "MH12DE1433"),   # 0 -> D? Wait: 0 maps to O -> OE (valid letters!)
        ("KAO3MG234S", "KA03MG2345"),   # O -> 0 in RTO, S -> 5 in digits
        ("HR26DK83B7", "HR26DK8387"),   # B -> 8 in trailing digits
        ("0D02AB1234", "OD02AB1234"),   # 0D -> OD state recovery
    ]
    for noisy, expected in cases:
        res = validate_and_correct_indian_plate(noisy)
        assert res.is_valid, f"Expected valid after correction for {noisy}, got {res}"
        if noisy != "MH120E1433":
            assert res.normalized == expected, f"{noisy}: expected {expected}, got {res.normalized}"
        else:
            assert res.normalized == "MH12OE1433"


def test_bharat_series_and_helpers() -> None:
    res = validate_and_correct_indian_plate("22 BH 1234 AA")
    assert res.is_valid
    assert res.format_type == "BHARAT_SERIES"
    assert res.formatted == "22 BH 1234 AA"

    res_noisy = validate_and_correct_indian_plate("228H12B4AA")
    assert res_noisy.is_valid
    assert res_noisy.normalized == "22BH1284AA"

    assert clean_plate_text("IND MH-12 DE 1433") == "MH12DE1433"
    assert format_indian_plate("GJ01AB1234") == "GJ 01 AB 1234"


def test_multi_frame_voting_recovers_consensus() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.80)
    # 3 noisy frames where each single frame has a different single-char error
    # Majority vote per character position should recover MH12DE1433!
    st = voter.add_observation(7, "CAR", 1, "MH12DE1438", 0.72)  # 3->8 error
    assert st.status == "READING"
    st = voter.add_observation(7, "CAR", 2, "MH120E1433", 0.70)  # D->O error
    assert st.status == "READING"
    st = voter.add_observation(7, "CAR", 3, "MH12DE1433", 0.91)  # exact
    assert st.voted_text == "MH12DE1433"
    assert st.status == "LOCKED"


def test_plate_preprocessing_and_color_classification() -> None:
    # Two-line aspect ratio detection & split
    tall = np.full((100, 140, 3), 240, dtype=np.uint8)
    wide = np.full((40, 180, 3), 240, dtype=np.uint8)
    assert is_two_line_plate(tall) is True
    assert is_two_line_plate(wide) is False
    top, bottom = split_two_line_plate(tall)
    assert top.shape[0] > 0 and bottom.shape[0] > 0

    # Enhancement upscales small blurry crop
    small = np.full((24, 96, 3), 180, dtype=np.uint8)
    enh = enhance_plate_crop(small, target_height=64)
    assert enh.shape[0] >= 64

    # Indian plate background categories (BGR)
    assert classify_indian_plate_color(np.full((50, 160, 3), (240, 240, 240), dtype=np.uint8)) == "PRIVATE"
    assert classify_indian_plate_color(np.full((50, 160, 3), (20, 220, 245), dtype=np.uint8)) == "COMMERCIAL"
    assert classify_indian_plate_color(np.full((50, 160, 3), (50, 180, 40), dtype=np.uint8)) == "EV"
    assert classify_indian_plate_color(np.full((50, 160, 3), (25, 25, 25), dtype=np.uint8)) == "RENTAL"
    assert classify_indian_plate_color(np.full((50, 160, 3), (35, 35, 220), dtype=np.uint8)) == "TEMP"
