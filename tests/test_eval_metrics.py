"""Unit tests for eval/metrics.py on tiny hand-made examples."""

from __future__ import annotations

import pytest

from eval.metrics import (
    DetBox,
    bootstrap_vehicle_cis,
    box_iou,
    compute_breakdowns,
    compute_detection_metrics,
    compute_end_to_end_metrics,
    compute_ocr_metrics,
    compute_speed_metrics,
    levenshtein_distance,
)


def test_box_iou_and_detection_metrics_hand_example() -> None:
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)

    gt = [
        DetBox(frame_idx=1, bbox=(0, 0, 10, 10), label="plate"),
        DetBox(frame_idx=2, bbox=(0, 0, 10, 10), label="plate"),
    ]
    pred = [
        DetBox(frame_idx=1, bbox=(0, 0, 10, 10), label="plate", conf=0.95),  # TP (IoU=1.0)
        DetBox(frame_idx=1, bbox=(50, 50, 60, 60), label="plate", conf=0.80),  # FP
        # frame 2 missed -> FN
    ]
    m = compute_detection_metrics(gt, pred)
    assert m["precision_50"] == pytest.approx(0.5)
    assert m["recall_50"] == pytest.approx(0.5)
    assert m["f1_50"] == pytest.approx(0.5)
    assert m["mAP50"] == pytest.approx(0.5)
    assert m["mAP50_95"] == pytest.approx(0.5)


def test_ocr_metrics_before_and_after_format_correction() -> None:
    assert levenshtein_distance("MH12DE1433", "MH120E1433") == 1
    samples = [
        {"true_plate": "MH12DE1433", "raw_pred": "MH120E1433"},  # fixed by 0->D
        {"true_plate": "DL01AB1234", "raw_pred": "DL01AB1234"},  # exact
    ]
    m = compute_ocr_metrics(samples)
    before = m["before_correction"]
    after = m["after_correction"]

    assert before["exact_accuracy"] == pytest.approx(0.5)
    assert before["cer"] == pytest.approx(1.0 / 20.0)
    assert before["confusion_matrix"]["D"]["0"] == 1

    assert after["exact_accuracy"] == pytest.approx(1.0)
    assert after["cer"] == pytest.approx(0.0)
    assert after["confusion_matrix"] == {}


def test_end_to_end_metrics_breakdowns_and_cis() -> None:
    gt = [
        {"vehicle_id": "v1", "plate_text": "MH12DE1433", "readable": "yes", "day_or_night": "day", "one_or_two_line": "one", "plate_width_px": 120},
        {"vehicle_id": "v2", "plate_text": "DL3CAB1234", "readable": "yes", "day_or_night": "night", "one_or_two_line": "one", "plate_width_px": 80},
        {"vehicle_id": "v3", "plate_text": "KA03MG2345", "readable": "yes", "day_or_night": "night", "one_or_two_line": "two", "plate_width_px": 50},
    ]
    pred = [
        {"matched_vehicle_id": "v1", "track_id": 10, "status": "LOCKED", "plate_text": "MH12DE1433"},  # TP
        {"matched_vehicle_id": "v1", "track_id": 11, "status": "REVIEW", "plate_text": "MH12DE1"},     # ID switch + REVIEW
        {"matched_vehicle_id": "v2", "track_id": 12, "status": "LOCKED", "plate_text": "DL3CAB9999"},  # FP + FN on v2
        # v3 missed -> FN
        {"matched_vehicle_id": None, "track_id": 99, "status": "LOCKED", "plate_text": "GJ01AA0001"},  # unmatched FP
    ]
    e2e = compute_end_to_end_metrics(gt, pred)
    assert e2e["tp"] == 1
    assert e2e["fp"] == 2
    assert e2e["fn"] == 2
    assert e2e["precision"] == pytest.approx(1 / 3)
    assert e2e["recall"] == pytest.approx(1 / 3)
    assert e2e["f1"] == pytest.approx(1 / 3)
    assert e2e["review_count"] == 1
    assert e2e["review_rate"] == pytest.approx(1 / 4)
    assert e2e["id_switches"] == 1

    bd = compute_breakdowns(gt, pred)
    assert bd["day_or_night"]["day"]["tp"] == 1
    assert bd["day_or_night"]["night"]["fn"] == 2
    assert bd["one_or_two_line"]["two"]["fn"] == 1
    assert bd["plate_width"]["100-149px"]["tp"] == 1

    cis = bootstrap_vehicle_cis(gt, pred, n_bootstrap=100, seed=7)
    assert cis["f1"] is not None and 0.0 <= cis["f1"][0] <= cis["f1"][1] <= 1.0


def test_speed_metrics_percentiles() -> None:
    lat = {"detect": [10.0, 20.0, 30.0, 40.0, 50.0], "total": [100.0, 100.0, 100.0]}
    s = compute_speed_metrics(lat)
    assert s["fps"] == pytest.approx(10.0)
    assert s["stages"]["detect"]["p50_ms"] == pytest.approx(30.0)
    assert s["stages"]["detect"]["p95_ms"] == pytest.approx(48.0)
