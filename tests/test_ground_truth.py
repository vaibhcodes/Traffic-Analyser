"""TDD tests for detector-independent ground-truth schema, validation, crosswalk & converters."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.ground_truth import (
    compute_qa_summary,
    crosswalk_legacy_csv,
    export_paddleocr_labels,
    export_yolo_plate_labels,
    reconcile_double_check,
    validate_ground_truth,
)


def _sample_gt_doc() -> dict:
    return {
        "schema": "numbernetra-gt-v1",
        "frame_origin": "0-indexed",
        "frames": [
            # Empty frame (no vehicles, no plates)
            {
                "video_id": "vid_001",
                "frame_index": 0,
                "source_timestamp_sec": 0.0,
                "orig_width": 1920,
                "orig_height": 1080,
                "lighting": "day",
                "vehicles": [],
                "plates": [],
            },
            # Two vehicles crossing together in the same frame (frame_index=10)
            {
                "video_id": "vid_001",
                "frame_index": 10,
                "source_timestamp_sec": 0.33,
                "orig_width": 1920,
                "orig_height": 1080,
                "lighting": "day",
                "vehicles": [
                    {
                        "vehicle_id": "v1",
                        "vehicle_class": "Sedan",
                        "bbox": [200, 300, 600, 650],
                        "occlusion": "partial",
                        "visible": True,
                        "zone_eligible": True,
                    },
                    {
                        "vehicle_id": "v2",
                        "vehicle_class": "Three-wheeler",
                        "bbox": [450, 320, 820, 700],
                        "occlusion": "partial",
                        "visible": True,
                        "zone_eligible": True,
                    },
                ],
                "plates": [
                    {
                        "plate_id": "p1",
                        "vehicle_id": "v1",
                        "bbox": [310, 520, 460, 560],
                        "width_px": 150,
                        "layout": "plate_one_line",
                        "readable": True,
                        "raw_text": "MH 12 DE 1433",
                        "normalized_text": "MH12DE1433",
                        "unreadable_reason": None,
                        "reviewed": True,
                        "zone_eligible": True,
                    },
                    {
                        "plate_id": "p2",
                        "vehicle_id": "v2",
                        "bbox": [580, 560, 680, 610],
                        "width_px": 100,
                        "layout": "plate_two_line",
                        "readable": False,
                        "raw_text": None,
                        "normalized_text": None,
                        "unreadable_reason": "motion_blur",
                        "reviewed": True,
                        "zone_eligible": True,
                    },
                ],
            },
            # Second video sharing the EXACT SAME frame_index=10 and vehicle_id="v1"
            {
                "video_id": "vid_002",
                "frame_index": 10,
                "source_timestamp_sec": 0.40,
                "orig_width": 1280,
                "orig_height": 720,
                "lighting": "night",
                "vehicles": [
                    {
                        "vehicle_id": "v1",
                        "vehicle_class": "Two-wheeler",
                        "bbox": [100, 200, 300, 500],
                        "occlusion": "none",
                        "visible": True,
                        "zone_eligible": True,
                    }
                ],
                "plates": [
                    {
                        "plate_id": "p1",
                        "vehicle_id": "v1",
                        "bbox": [160, 400, 250, 445],
                        "width_px": 90,
                        "layout": "plate_two_line",
                        "readable": True,
                        "raw_text": "DL 3 CAB 1234",
                        "normalized_text": "DL3CAB1234",
                        "unreadable_reason": None,
                        "reviewed": True,
                        "zone_eligible": True,
                    }
                ],
            },
        ],
        "tracks": [
            {"video_id": "vid_001", "vehicle_id": "v1", "first_frame": 5, "last_frame": 25},
            {"video_id": "vid_001", "vehicle_id": "v2", "first_frame": 8, "last_frame": 30},
            {"video_id": "vid_002", "vehicle_id": "v1", "first_frame": 1, "last_frame": 20},
        ],
    }


def test_valid_multi_video_crossing_empty_and_unreadable() -> None:
    doc = _sample_gt_doc()
    validate_ground_truth(doc)
    qa = compute_qa_summary(doc)
    assert qa["frames"] == 3
    assert qa["empty_frames"] == 1
    assert qa["vehicles"] == 3
    assert qa["plates"] == 3
    assert qa["readable_plates"] == 2
    assert qa["unreadable_plates"] == 1
    assert qa["by_layout"]["plate_one_line"] == 1
    assert qa["by_layout"]["plate_two_line"] == 2
    assert qa["by_lighting"]["day"] == 2
    assert qa["by_lighting"]["night"] == 1
    # Privacy check: aggregated QA must never expose raw plate strings
    qa_str = str(qa)
    assert "MH12DE1433" not in qa_str
    assert "DL3CAB1234" not in qa_str


def test_validation_rejects_truncated_box_orphan_duplicate_empty_interval_and_unmapped() -> None:
    # Truncated / out-of-bounds box
    bad = _sample_gt_doc()
    bad["frames"][1]["plates"][0]["bbox"] = [1800, 520, 2000, 560]
    with pytest.raises(ValueError, match="out of bounds"):
        validate_ground_truth(bad)

    # Orphan plate referencing missing vehicle_id
    bad = _sample_gt_doc()
    bad["frames"][1]["plates"][0]["vehicle_id"] = "v999"
    with pytest.raises(ValueError, match="orphan"):
        validate_ground_truth(bad)

    # Duplicate (video_id, frame_index)
    bad = _sample_gt_doc()
    bad["frames"].append(bad["frames"][0])
    with pytest.raises(ValueError, match="duplicate frame"):
        validate_ground_truth(bad)

    # Empty track interval (last_frame < first_frame)
    bad = _sample_gt_doc()
    bad["tracks"][0]["last_frame"] = 2
    with pytest.raises(ValueError, match="interval"):
        validate_ground_truth(bad)

    # Unmapped vehicle class
    bad = _sample_gt_doc()
    bad["frames"][1]["vehicles"][0]["vehicle_class"] = "Spaceship"
    with pytest.raises(ValueError, match="unmapped"):
        validate_ground_truth(bad)

    # Unreviewed label
    bad = _sample_gt_doc()
    bad["frames"][1]["plates"][0]["reviewed"] = False
    with pytest.raises(ValueError, match="unreviewed"):
        validate_ground_truth(bad)


def test_crosswalk_legacy_csv_and_exports(tmp_path: Path) -> None:
    legacy = tmp_path / "vid_010.csv"
    legacy.write_text(
        "vehicle_id,first_frame,last_frame,plate_text,plate_width_px,one_or_two_line,day_or_night,readable\n"
        "v1,10,40,MH12DE1433,120,one,day,yes\n"
        "v2,20,50,,55,two,night,no\n",
        encoding="utf-8",
    )
    gt = crosswalk_legacy_csv("vid_010", legacy)
    assert gt["tracks"][0]["video_id"] == "vid_010"
    assert gt["tracks"][0]["normalized_text"] == "MH12DE1433"
    assert gt["tracks"][1]["raw_text"] is None
    assert gt["tracks"][1]["readable"] is False

    yolo_dir = tmp_path / "yolo_labels"
    export_yolo_plate_labels(_sample_gt_doc(), yolo_dir)
    # Empty frame produces empty .txt file (important negative!)
    assert (yolo_dir / "vid_001_f000000.txt").read_text(encoding="utf-8") == ""
    lines = (yolo_dir / "vid_001_f000010.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("0 ")  # plate_one_line
    assert lines[1].startswith("1 ")  # plate_two_line

    ocr_txt = tmp_path / "ocr.txt"
    n_ocr = export_paddleocr_labels(_sample_gt_doc(), ocr_txt)
    assert n_ocr == 2  # unreadable skipped
    content = ocr_txt.read_text(encoding="utf-8")
    assert "MH12DE1433" in content
    assert "DL3CAB1234" in content


def test_double_check_reconciliation_flags_0o_and_1i() -> None:
    primary = {
        ("vid_001", "p1"): "MH12OE1433",
        ("vid_001", "p2"): "DL1IAB1234",
        ("vid_001", "p3"): "KA03MG2345",
    }
    secondary = {
        ("vid_001", "p1"): "MH120E1433",
        ("vid_001", "p2"): "DL11AB1234",
        ("vid_001", "p3"): "KA03MG2345",
    }
    rec = reconcile_double_check(primary, secondary)
    assert rec["total_checked"] == 3
    assert rec["agreements"] == 1
    assert rec["disagreements"] == 2
    assert rec["confusable_0_o"] == 1
    assert rec["confusable_1_i"] == 1
