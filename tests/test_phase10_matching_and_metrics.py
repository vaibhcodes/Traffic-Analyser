"""TDD tests for Phase 10: prediction matching, double-TP fix, bootstrap groups & run IDs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.matching import match_predictions_to_gt
from eval.metrics import (
    DetBox,
    bootstrap_group_cis,
    compute_detection_metrics,
    compute_end_to_end_metrics,
)
from eval.run_eval import run_eval, validate_prediction_records


def test_hand_checkable_strict_event_scoring_no_double_tp() -> None:
    # 2 readable GT vehicles, 1 correct lock, 1 duplicate of that lock, 1 missed, 1 unmatched lock
    # Strict event scoring MUST yield: TP=1, FP=2, FN=1, P=1/3, R=1/2, F1=0.4!
    gt = [
        {"vehicle_id": "v1", "plate_text": "MH12DE1433", "readable": "yes"},
        {"vehicle_id": "v2", "plate_text": "DL3CAB1234", "readable": "yes"},
    ]
    preds = [
        {"matched_vehicle_id": "v1", "track_id": 10, "status": "LOCKED", "plate_text": "MH12DE1433"},
        {"matched_vehicle_id": "v1", "track_id": 11, "status": "LOCKED", "plate_text": "MH12DE1433"},
        {"matched_vehicle_id": None, "track_id": 99, "status": "LOCKED", "plate_text": "KA03MG2345"},
    ]
    m = compute_end_to_end_metrics(gt, preds)
    assert m["tp"] == 1
    assert m["fp"] == 2
    assert m["fn"] == 1
    assert m["precision"] == pytest.approx(1 / 3)
    assert m["recall"] == pytest.approx(1 / 2)
    assert m["f1"] == pytest.approx(0.4)
    assert m["track_fragmentations"] == 1


def test_unreadable_vehicle_locked_reported_separately() -> None:
    gt = [{"vehicle_id": "v_u", "plate_text": "", "readable": "no"}]
    preds = [{"matched_vehicle_id": "v_u", "track_id": 5, "status": "LOCKED", "plate_text": "MH12DE1433"}]
    m = compute_end_to_end_metrics(gt, preds)
    assert m["tp"] == 0
    assert m["fp"] == 1
    assert m["fn"] == 0
    assert m["unreadable_locked_fp"] == 1


def test_empty_predictions_and_empty_labels() -> None:
    gt = [{"vehicle_id": "v1", "plate_text": "MH12DE1433", "readable": "yes"}]
    m_no_pred = compute_end_to_end_metrics(gt, [])
    assert m_no_pred["tp"] == 0 and m_no_pred["fn"] == 1 and m_no_pred["precision"] is None

    m_no_gt = compute_end_to_end_metrics([], [{"matched_vehicle_id": None, "track_id": 1, "status": "LOCKED", "plate_text": "MH12DE1433"}])
    assert m_no_gt["tp"] == 0 and m_no_gt["fp"] == 1 and m_no_gt["recall"] is None


def test_matching_uses_video_time_and_geometry_never_ocr_text() -> None:
    gt = [
        {"video_id": "vid1", "vehicle_id": "v1", "first_frame": 10, "last_frame": 30, "bbox": [100, 100, 300, 300], "plate_text": "MH12DE1433"},
        {"video_id": "vid1", "vehicle_id": "v2", "first_frame": 10, "last_frame": 30, "bbox": [500, 100, 700, 300], "plate_text": "DL3CAB1234"},
    ]
    # Prediction has SWAPPED wrong OCR text matching v2, but geometry & time belong to v1!
    preds = [
        {"video_id": "vid1", "track_id": 77, "first_frame": 12, "last_frame": 28, "bbox": [105, 102, 295, 298], "plate_text": "DL3CAB1234", "status": "LOCKED"},
    ]
    matched = match_predictions_to_gt(gt, preds)
    assert matched[0]["matched_vehicle_id"] == "v1"


def test_matching_fails_without_geometry_and_without_manual_map() -> None:
    gt = [{"video_id": "vid1", "vehicle_id": "v1", "first_frame": 1, "last_frame": 10}]
    preds = [{"video_id": "vid1", "track_id": 1, "first_frame": 1, "last_frame": 10, "status": "LOCKED", "plate_text": "MH12DE1433"}]
    with pytest.raises(ValueError, match="geometry"):
        match_predictions_to_gt(gt, preds)


def test_detection_metrics_namespace_frames_by_video_id() -> None:
    gt = [
        DetBox(frame_idx=10, bbox=(0, 0, 10, 10), label="plate_one_line", video_id="vid1"),
        DetBox(frame_idx=10, bbox=(0, 0, 10, 10), label="plate_one_line", video_id="vid2"),
    ]
    # Only vid1 has a prediction on frame 10 — vid2 MUST count as FN (not cross-match vid1!)
    pred = [
        DetBox(frame_idx=10, bbox=(0, 0, 10, 10), label="plate_one_line", conf=0.9, video_id="vid1"),
    ]
    m = compute_detection_metrics(gt, pred)
    assert m["recall_50"] == pytest.approx(0.5)


def test_bootstrap_group_cis_preserve_unmatched_and_guard_few_groups() -> None:
    # Fewer than 3 independent videos -> return None with reason
    gt_small = [{"video_id": "v1", "vehicle_id": "a", "plate_text": "MH12DE1433", "readable": "yes"}]
    pr_small = [{"video_id": "v1", "matched_vehicle_id": None, "status": "LOCKED", "plate_text": "XX00XX0000"}]
    res_small = bootstrap_group_cis(gt_small, pr_small, min_groups=3)
    assert res_small["f1"] is None
    assert res_small["reason"] == "insufficient_independent_groups"


def test_run_eval_rejects_raw_event_records_and_writes_unique_run_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="matched_vehicle_id"):
        validate_prediction_records([{"track_id": 1, "status": "LOCKED", "plate_text": "MH12DE1433"}])

    j_path, m_path = run_eval(split="val", run_id="smoke01", out_dir=str(tmp_path))
    assert "val" in j_path.name and "smoke01" in j_path.name
    assert j_path.exists() and m_path.exists()
    data = json.loads(j_path.read_text(encoding="utf-8"))
    assert data["run_id"] == "smoke01"


def test_wrong_lock_counts_as_fp_and_fn_on_readable_vehicle() -> None:
    gt = [{"vehicle_id": "v1", "plate_text": "MH12DE1433", "readable": "yes"}]
    preds = [{"matched_vehicle_id": "v1", "track_id": 3, "status": "LOCKED", "plate_text": "MH12DE9999"}]
    m = compute_end_to_end_metrics(gt, preds)
    assert m["tp"] == 0
    assert m["fp"] == 1
    assert m["fn"] == 1


def test_matching_uses_frame_trajectory_and_repeated_track_ids() -> None:
    gt = [
        {
            "video_id": "vid1",
            "vehicle_id": "v1",
            "first_frame": 1,
            "last_frame": 4,
            "frame_bboxes": {
                "1": [10, 10, 50, 50],
                "2": [20, 10, 60, 50],
                "3": [30, 10, 70, 50],
                "4": [40, 10, 80, 50],
            },
        },
        {
            "video_id": "vid1",
            "vehicle_id": "v2",
            "first_frame": 20,
            "last_frame": 23,
            "frame_bboxes": {
                "20": [200, 10, 240, 50],
                "21": [210, 10, 250, 50],
            },
        },
    ]
    # Same tracker ID reused across two separate instances in the same video
    preds = [
        {
            "video_id": "vid1",
            "track_id": 7,
            "track_instance": "t7_a",
            "first_frame": 1,
            "last_frame": 4,
            "frame_bboxes": {"1": [11, 10, 51, 50], "2": [21, 10, 61, 50]},
            "status": "LOCKED",
            "plate_text": "MH12DE1433",
        },
        {
            "video_id": "vid1",
            "track_id": 7,
            "track_instance": "t7_b",
            "first_frame": 20,
            "last_frame": 23,
            "frame_bboxes": {"20": [202, 10, 242, 50], "21": [212, 10, 252, 50]},
            "status": "LOCKED",
            "plate_text": "DL3CAB1234",
        },
    ]
    manual = {("vid1", "t7_a"): "v1", ("vid1", "t7_b"): "v2"}
    matched_traj = match_predictions_to_gt(gt, preds)
    assert [r["matched_vehicle_id"] for r in matched_traj] == ["v1", "v2"]

    matched_manual = match_predictions_to_gt(gt, preds, manual_mapping=manual)
    assert [r["matched_vehicle_id"] for r in matched_manual] == ["v1", "v2"]


def test_matching_requires_video_id() -> None:
    gt = [{"vehicle_id": "v1", "first_frame": 1, "last_frame": 5, "bbox": [0, 0, 10, 10]}]
    preds = [{"track_id": 1, "first_frame": 1, "last_frame": 5, "bbox": [0, 0, 10, 10]}]
    with pytest.raises(ValueError, match="video_id"):
        match_predictions_to_gt(gt, preds)


def test_bootstrap_group_cis_preserves_unmatched_predictions_with_three_videos() -> None:
    # 3 videos, each has 1 correct locked vehicle AND 1 unmatched locked FP
    # Precision in every video (and every bootstrap resample!) MUST be exactly 0.5
    gt = [
        {"video_id": "vid1", "vehicle_id": "v1", "plate_text": "MH12DE1433", "readable": "yes"},
        {"video_id": "vid2", "vehicle_id": "v2", "plate_text": "DL3CAB1234", "readable": "yes"},
        {"video_id": "vid3", "vehicle_id": "v3", "plate_text": "KA03MG2345", "readable": "yes"},
    ]
    preds = [
        {"video_id": "vid1", "matched_vehicle_id": "v1", "status": "LOCKED", "plate_text": "MH12DE1433"},
        {"video_id": "vid1", "matched_vehicle_id": None, "status": "LOCKED", "plate_text": "GJ01AA0001"},
        {"video_id": "vid2", "matched_vehicle_id": "v2", "status": "LOCKED", "plate_text": "DL3CAB1234"},
        {"video_id": "vid2", "matched_vehicle_id": None, "status": "LOCKED", "plate_text": "GJ01AA0002"},
        {"video_id": "vid3", "matched_vehicle_id": "v3", "status": "LOCKED", "plate_text": "KA03MG2345"},
        {"video_id": "vid3", "matched_vehicle_id": None, "status": "LOCKED", "plate_text": "GJ01AA0003"},
    ]
    res = bootstrap_group_cis(gt, preds, min_groups=3, n_bootstrap=200, seed=7)
    assert res["reason"] is None
    assert res["n_groups"] == 3
    assert res["precision"] == (0.5, 0.5)
    assert res["recall"] == (1.0, 1.0)


def test_run_eval_uses_group_cis_and_distinguishes_fragmentation_from_id_switches(tmp_path: Path) -> None:
    gt_csv = tmp_path / "gt.csv"
    gt_csv.write_text(
        "video_id,vehicle_id,first_frame,last_frame,plate_text,plate_width_px,one_or_two_line,day_or_night,readable\n"
        "vid1,v1,1,10,MH12DE1433,100,one,day,yes\n"
        "vid1,v2,15,25,,80,one,day,no\n",
        encoding="utf-8",
    )
    preds = [
        {"video_id": "vid1", "matched_vehicle_id": "v1", "track_id": 1, "status": "LOCKED", "plate_text": "MH12DE1433"},
        {"video_id": "vid1", "matched_vehicle_id": "v1", "track_id": 2, "status": "LOCKED", "plate_text": "MH12DE1433"},
        {"video_id": "vid1", "matched_vehicle_id": "v2", "track_id": 3, "status": "LOCKED", "plate_text": "DL3CAB1234"},
    ]
    pred_json = tmp_path / "preds.json"
    pred_json.write_text(json.dumps(preds), encoding="utf-8")

    j_path, m_path = run_eval(
        split="val",
        run_id="r1",
        config_tag="cfgA",
        gt_csv=str(gt_csv),
        pred_json=str(pred_json),
        out_dir=str(tmp_path / "out"),
        n_bootstrap=50,
    )
    assert "cfgA" in j_path.name
    data = json.loads(j_path.read_text(encoding="utf-8"))
    assert data["config_tag"] == "cfgA"
    assert data["end_to_end"]["unreadable_locked_fp"] == 1
    assert data["end_to_end"]["track_fragmentations"] == 1
    assert data["confidence_intervals_95"]["reason"] == "insufficient_independent_groups"

    md = m_path.read_text(encoding="utf-8")
    assert "Track fragmentations: `1`" in md
    assert "Temporal ID switches: `not measured`" in md
    assert "Unreadable-vehicle locked FPs: `1`" in md
    assert "insufficient_independent_groups" in md


def test_app_track_geometry_sidecar_record() -> None:
    from app import TrackGeometryRecorder

    rec = TrackGeometryRecorder(video_id="vid_opaque_01", run_id="run01")
    rec.record(track_id=5, frame_idx=10, time_sec=0.4, bbox=(100, 120, 260, 280))
    rec.record(track_id=5, frame_idx=12, time_sec=0.48, bbox=(104, 122, 264, 282))
    closed = rec.close(track_id=5)
    assert closed is not None
    assert closed["video_id"] == "vid_opaque_01"
    assert closed["run_id"] == "run01"
    assert closed["track_id"] == 5
    assert closed["track_instance"] == "vid_opaque_01:run01:5:10"
    assert closed["first_frame"] == 10
    assert closed["last_frame"] == 12
    assert closed["first_time_sec"] == pytest.approx(0.4)
    assert closed["last_time_sec"] == pytest.approx(0.48)
    assert closed["bbox"] == [100.0, 120.0, 260.0, 280.0]
    assert closed["frame_bboxes"]["10"] == [100.0, 120.0, 260.0, 280.0]
    assert closed["frame_bboxes"]["12"] == [104.0, 122.0, 264.0, 282.0]
