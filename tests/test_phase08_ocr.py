"""TDD tests for Phase 08: correction corruption tracking, ambiguity & manual-vs-detector crops."""

from __future__ import annotations

import pytest

from eval.ocr_experiments import (
    compare_manual_vs_detector_crops,
    evaluate_correction_impact,
    find_ambiguous_series_rewrites,
)


def test_evaluate_correction_impact_counts_corrupted_and_fixed() -> None:
    samples = [
        {"true_plate": "MH12DE1433", "raw_pred": "MH120E1433"},  # fixed by 0 -> D
        {"true_plate": "DL3CAB1234", "raw_pred": "DL3CAB1234"},  # stayed exact
        {"true_plate": "MH12IO1433", "raw_pred": "MH12IO1433"},  # valid? No -> invalid/unchanged
        {"true_plate": "MH12QE1433", "raw_pred": "MH120E1433"},  # 0->D gives DE != QE (corrupted/wrong rewrite)
    ]
    res = evaluate_correction_impact(samples)
    assert res["sample_count"] == 4
    assert res["fixed_by_correction"] == 1
    assert res["correct_reads_corrupted"] == 0
    assert res["before_exact_acc"] == pytest.approx(0.5)
    assert "before_cer" in res and "after_cer" in res
    assert res["ambiguous_count"] >= 1


def test_find_ambiguous_series_rewrites_detects_0_dq_and_1_lt() -> None:
    # '0' in series slot can plausibly be 'D' or 'Q'
    cands_0 = find_ambiguous_series_rewrites("MH120E1433")
    assert "MH12DE1433" in cands_0
    assert "MH12QE1433" in cands_0

    # '1' in series slot can plausibly be 'L' or 'T'
    cands_1 = find_ambiguous_series_rewrites("MH121E1433")
    assert "MH12LE1433" in cands_1
    assert "MH12TE1433" in cands_1

    # Clean unambiguous plate returns only itself
    assert find_ambiguous_series_rewrites("MH12DE1433") == ["MH12DE1433"]


def test_compare_manual_vs_detector_crops_separates_localization_failures() -> None:
    manual = [
        {"id": "p1", "true_plate": "MH12DE1433", "pred": "MH12DE1433"},  # both ok
        {"id": "p2", "true_plate": "DL3CAB1234", "pred": "DL3CAB1234"},  # manual ok, detector bad -> localization fail
        {"id": "p3", "true_plate": "KA03MG2345", "pred": "KA03MG9999"},  # manual bad -> recognition fail
    ]
    detector = [
        {"id": "p1", "true_plate": "MH12DE1433", "pred": "MH12DE1433"},
        {"id": "p2", "true_plate": "DL3CAB1234", "pred": "DL3CAB12"},    # truncated crop
        {"id": "p3", "true_plate": "KA03MG2345", "pred": "KA03MG9999"},
    ]
    comp = compare_manual_vs_detector_crops(manual, detector)
    assert comp["total_paired"] == 3
    assert comp["manual_exact_acc"] == pytest.approx(2 / 3)
    assert comp["detector_exact_acc"] == pytest.approx(1 / 3)
    assert comp["localization_failures"] == 1
    assert comp["recognition_failures"] == 1
