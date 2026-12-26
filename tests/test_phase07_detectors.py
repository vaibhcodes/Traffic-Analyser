"""TDD tests for Phase 07 detector fixes: class metadata, letterbox remap, dedup & width buckets."""

from __future__ import annotations

import pytest

from eval.detector_compare import (
    compute_plate_recall_by_width_and_gates,
    write_experiment_config,
)
from eval.metrics import DetBox
from src.detector import (
    PlateDetection,
    VehicleDetection,
    assign_plates_to_vehicles,
    map_vehicle_label,
    remap_letterbox_box,
    resolve_vehicle_class_ids,
)


def test_resolve_vehicle_class_ids_handles_coco_uvh26_and_one_based_and_rejects_mismatch() -> None:
    coco_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    assert resolve_vehicle_class_ids(coco_names, [2, 3, 5, 7]) == [2, 3, 5, 7]

    uvh_zero = {
        0: "Hatchback", 1: "Sedan", 2: "SUV", 3: "MUV", 4: "Bus", 5: "Truck",
        6: "Three-wheeler", 7: "Two-wheeler", 8: "LCV", 9: "Mini-bus",
        10: "Tempo-traveller", 11: "Bicycle", 12: "Van", 13: "Others",
    }
    # Passing COCO filter [2, 3, 5, 7] against UVH-26 MUST fail rather than silently dropping classes!
    with pytest.raises(ValueError, match="COCO"):
        resolve_vehicle_class_ids(uvh_zero, [2, 3, 5, 7])

    # Auto-resolve (requested=None) keeps ALL 14 UVH-26 classes (including 1-based maps!)
    assert len(resolve_vehicle_class_ids(uvh_zero, None)) == 14
    uvh_one_based = {k + 1: v for k, v in uvh_zero.items()}
    assert resolve_vehicle_class_ids(uvh_one_based, None) == list(range(1, 15))
    assert map_vehicle_label("Others", 13) == "OTHER"

    # Missing / empty class metadata fails clearly
    with pytest.raises(ValueError, match="metadata"):
        resolve_vehicle_class_ids({}, None)


def test_letterbox_box_remap_and_duplicate_overlap_assignment() -> None:
    # 1920x1080 resized to 640x640 letterbox: scale=640/1920=1/3, scaled=640x360, pad_y=140
    box_net = (100.0, 200.0, 300.0, 260.0)
    ox1, oy1, ox2, oy2 = remap_letterbox_box(box_net, orig_hw=(1080, 1920), net_hw=(640, 640))
    assert ox1 == pytest.approx(300.0, abs=1.0)
    assert oy1 == pytest.approx(180.0, abs=1.0)
    assert ox2 == pytest.approx(900.0, abs=1.0)
    assert oy2 == pytest.approx(360.0, abs=1.0)

    # Duplicate crop detections of the SAME physical plate must never be assigned twice
    v1 = VehicleDetection(track_id=1, bbox=(100, 100, 300, 300), cls_id=2, label="CAR", conf=0.9)
    v2 = VehicleDetection(track_id=2, bbox=(120, 100, 320, 300), cls_id=2, label="CAR", conf=0.88)
    p_dup_a = PlateDetection(bbox=(180, 220, 240, 250), conf=0.92, source="yolo", cls_name="plate_one_line")
    p_dup_b = PlateDetection(bbox=(181, 221, 241, 251), conf=0.85, source="yolo", cls_name="plate_one_line")

    assigned = assign_plates_to_vehicles([p_dup_a, p_dup_b], [v1, v2], nms_iou_thresh=0.5)
    assert len(assigned) == 1


def test_recall_by_original_width_buckets_gates_and_height_failures() -> None:
    gt = [
        DetBox(1, (0, 0, 40, 12), "plate_one_line"),   # <48, height=12 (<16 -> height fail)
        DetBox(2, (0, 0, 52, 20), "plate_one_line"),   # 48-59
        DetBox(3, (0, 0, 80, 24), "plate_one_line"),   # 60-99
        DetBox(4, (0, 0, 120, 30), "plate_one_line"),  # 100-149
        DetBox(5, (0, 0, 180, 40), "plate_one_line"),  # 150+
    ]
    pred = [
        DetBox(1, (0, 0, 40, 12), "plate_one_line", 0.9),   # passes raw, filtered by min_width & min_height
        DetBox(2, (0, 0, 52, 20), "plate_one_line", 0.9),
        DetBox(3, (0, 0, 80, 24), "plate_one_line", 0.9),
        DetBox(4, (0, 0, 120, 30), "plate_one_line", 0.9),
        DetBox(5, (0, 0, 180, 40), "plate_one_line", 0.9),
    ]
    report = compute_plate_recall_by_width_and_gates(gt, pred, min_width=48, min_height=16)
    assert report["before_gates"]["<48"] == pytest.approx(1.0)
    assert report["after_gates"]["<48"] == pytest.approx(0.0)
    assert report["after_gates"]["48-59"] == pytest.approx(1.0)
    assert report["after_gates"]["60-99"] == pytest.approx(1.0)
    assert report["after_gates"]["100-149"] == pytest.approx(1.0)
    assert report["after_gates"]["150+"] == pytest.approx(1.0)
    assert report["height_failures"] == 1


def test_write_experiment_config_per_run(tmp_path) -> None:
    cfg_path = write_experiment_config(
        out_dir=tmp_path,
        run_name="yolo26n_img640",
        weights="yolo26n.pt",
        imgsz=640,
        seed=42,
        classes={0: "plate_one_line", 1: "plate_two_line"},
    )
    assert cfg_path.exists()
    text = cfg_path.read_text(encoding="utf-8")
    assert "plate_one_line" in text
    assert "yolo26n.pt" in text
