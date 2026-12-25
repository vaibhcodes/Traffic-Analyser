"""Unit tests for two-class plate detection, UVH-26 mapping, 1-to-1 assignment, and selection."""

from __future__ import annotations

import numpy as np
import pytest

from eval.detector_compare import (
    DetectorRunResult,
    compute_small_plate_recall,
    render_comparison_table,
    select_best_plate_detector,
)
from eval.metrics import DetBox
from src.detector import (
    PlateDetection,
    VehicleDetection,
    assign_plates_to_vehicles,
    map_vehicle_label,
)
from src.ocr_engine import PlateOCREngine


def test_uvh26_and_coco_indian_vehicle_mapping() -> None:
    assert map_vehicle_label("Three-wheeler", 0) == "AUTO"
    assert map_vehicle_label("auto-rickshaw", 0) == "AUTO"
    assert map_vehicle_label("Two-wheeler", 1) == "BIKE"
    assert map_vehicle_label("Tempo-traveller", 7) == "TEMPO"
    assert map_vehicle_label("Light Commercial Vehicle", 8) == "LCV"
    assert map_vehicle_label("Mini-bus", 9) == "MINIBUS"
    assert map_vehicle_label("Hatchback", 2) == "CAR"
    assert map_vehicle_label("Sedan", 3) == "CAR"
    assert map_vehicle_label("SUV", 4) == "CAR"
    assert map_vehicle_label("MUV", 5) == "CAR"
    assert map_vehicle_label("Van", 6) == "VAN"
    assert map_vehicle_label("Bus", 10) == "BUS"
    assert map_vehicle_label("Truck", 11) == "TRUCK"
    assert map_vehicle_label("Bicycle", 12) == "CYCLE"
    assert map_vehicle_label("Other", 13) == "OTHER"
    assert map_vehicle_label(None, 2) == "CAR"


def test_one_plate_box_never_assigned_to_two_vehicles() -> None:
    # Two overlapping vehicles both contain the same plate box
    v1 = VehicleDetection(track_id=1, bbox=(100, 100, 300, 300), cls_id=2, label="CAR", conf=0.9)
    v2 = VehicleDetection(track_id=2, bbox=(110, 100, 310, 300), cls_id=2, label="CAR", conf=0.85)
    shared_plate = PlateDetection(bbox=(180, 220, 240, 250), conf=0.92, source="yolo", cls_name="plate_one_line")

    assigned = assign_plates_to_vehicles([shared_plate], [v1, v2])
    assert len(assigned) == 1
    # Plate bbox appears at most once across all assigned vehicles
    assigned_bboxes = [p.bbox for p in assigned.values()]
    assert len(assigned_bboxes) == len(set(assigned_bboxes))


def test_ocr_engine_routes_two_line_by_detector_class() -> None:
    engine = PlateOCREngine(backend="none", split_two_line=True)
    engine.backend_name = "mock"
    calls: list[tuple[int, int]] = []

    def fake_read(img: np.ndarray) -> tuple[str, float]:
        calls.append(img.shape[:2])
        return ("MH12", 0.9) if img.shape[0] < 60 else ("MH12DE1433", 0.9)

    engine._read_single = fake_read  # type: ignore[method-assign]

    # Wide crop (aspect 0.24) forced as plate_two_line -> MUST split into 2 reads
    wide = np.full((64, 260, 3), 240, dtype=np.uint8)
    calls.clear()
    txt, _ = engine.read_plate(wide, plate_class="plate_two_line")
    assert len(calls) == 2
    assert txt == "MH12MH12"

    # Tall crop (aspect 0.60) forced as plate_one_line -> MUST NOT split (1 read)
    tall = np.full((120, 200, 3), 240, dtype=np.uint8)
    calls.clear()
    txt, _ = engine.read_plate(tall, plate_class="plate_one_line")
    assert len(calls) == 1
    assert txt == "MH12DE1433"


def test_small_plate_recall_and_selection_prefers_small_recall_and_speed() -> None:
    gt = [
        DetBox(frame_idx=1, bbox=(10, 10, 50, 25), label="plate_one_line"),   # width=40 (small)
        DetBox(frame_idx=2, bbox=(10, 10, 55, 25), label="plate_one_line"),   # width=45 (small)
        DetBox(frame_idx=3, bbox=(10, 10, 150, 50), label="plate_one_line"),  # width=140 (large)
    ]
    pred = [
        DetBox(frame_idx=1, bbox=(10, 10, 50, 25), label="plate_one_line", conf=0.9),  # hits small 1
        DetBox(frame_idx=3, bbox=(10, 10, 150, 50), label="plate_one_line", conf=0.9), # hits large
    ]
    assert compute_small_plate_recall(gt, pred, small_width_px=60.0) == pytest.approx(0.5)

    runs = [
        DetectorRunResult("yolo26n", "plate", 640, "full_frame", 0.72, 0.80, 0.50, 45.0, 22.0, 28.0),
        DetectorRunResult("yolo26s", "plate", 960, "full_frame", 0.90, 0.88, 0.58, 22.0, 45.0, 52.0),
        DetectorRunResult("slow_huge", "plate", 960, "full_frame", 0.91, 0.92, 0.61, 4.0, 250.0, 290.0),
    ]
    best = select_best_plate_detector(runs, min_fps=15.0)
    assert best is not None
    assert best.name == "yolo26s"

    table = render_comparison_table([
        DetectorRunResult("unmeasured", "vehicle", 640, None, None, None, None, None, None, None)
    ])
    assert "not measured" in table
