"""Vehicle Detection (YOLO11/YOLO26/UVH-26), Tracking (BoT-SORT), and Plate Localization.

Features:
  - Maps COCO & official UVH-26 Indian vehicle classes (e.g. Three-wheeler -> AUTO).
  - Two-class plate detector support: `plate_one_line` and `plate_two_line`.
  - Supports both `full_frame` (once per frame) and `per_vehicle` (per crop) modes.
  - Strict 1-to-1 plate-to-vehicle assignment: one plate box is NEVER given to two vehicles.
  - Fail-fast rules: raises RuntimeError if tracking fails or omits IDs; raises
    FileNotFoundError if plate model is missing without `--debug-heuristic`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Standard COCO vehicle class IDs
COCO_VEHICLE_LABELS: dict[int, str] = {
    1: "CYCLE",
    2: "CAR",
    3: "BIKE",
    5: "BUS",
    7: "TRUCK",
}

# Official UVH-26 (IISc Bengaluru Safe City) + generic Indian vehicle name normalization
INDIAN_CLASS_NAME_MAP: dict[str, str] = {
    "three-wheeler": "AUTO",
    "three_wheeler": "AUTO",
    "auto-rickshaw": "AUTO",
    "autorickshaw": "AUTO",
    "auto": "AUTO",
    "two-wheeler": "BIKE",
    "two_wheeler": "BIKE",
    "motorcycle": "BIKE",
    "scooter": "BIKE",
    "hatchback": "CAR",
    "sedan": "CAR",
    "suv": "CAR",
    "muv": "CAR",
    "car": "CAR",
    "van": "VAN",
    "tempo-traveller": "TEMPO",
    "tempo_traveller": "TEMPO",
    "tempo": "TEMPO",
    "light commercial vehicle": "LCV",
    "lcv": "LCV",
    "mini-bus": "MINIBUS",
    "mini_bus": "MINIBUS",
    "minibus": "MINIBUS",
    "bus": "BUS",
    "truck": "TRUCK",
    "bicycle": "CYCLE",
    "cycle": "CYCLE",
    "other": "OTHER",
    "others": "OTHER",
}

PLATE_CLASS_NAMES: dict[int, str] = {
    0: "plate_one_line",
    1: "plate_two_line",
}

COCO_DEFAULT_VEHICLE_IDS: tuple[int, ...] = (2, 3, 5, 7)


def resolve_vehicle_class_ids(
    model_names: dict[int, str] | list[str] | tuple[str, ...],
    requested_ids: list[int] | None,
) -> list[int]:
    """Resolve active vehicle class IDs from actual model metadata (supports 0- & 1-based).

    Prevents the COCO filter [2, 3, 5, 7] from silently filtering out Indian/UVH-26 classes.
    """
    if isinstance(model_names, (list, tuple)):
        names_map = {i: str(v) for i, v in enumerate(model_names)}
    elif isinstance(model_names, dict):
        names_map = {int(k): str(v) for k, v in model_names.items()}
    else:
        names_map = {}

    if not names_map:
        raise ValueError("Vehicle model is missing class metadata (`model.names`).")

    mapped_vehicle_ids = [
        cid for cid, raw in sorted(names_map.items())
        if raw.strip().lower() in INDIAN_CLASS_NAME_MAP
    ]
    if not mapped_vehicle_ids:
        raise ValueError("No recognized vehicle classes found in model metadata (`model.names`).")

    if requested_ids is None:
        return mapped_vehicle_ids

    # Guard against accidentally applying COCO [2, 3, 5, 7] to a UVH-26 / non-COCO checkpoint
    req_set = {int(i) for i in requested_ids}
    if req_set == set(COCO_DEFAULT_VEHICLE_IDS):
        lower_names = {v.strip().lower() for v in names_map.values()}
        if "three-wheeler" in lower_names or "hatchback" in lower_names or "tempo-traveller" in lower_names:
            raise ValueError(
                "Refusing to apply COCO vehicle_classes [2, 3, 5, 7] to a UVH-26/Indian model! "
                "Set `models.vehicle_classes: null` in config.yaml to keep all model vehicle classes."
            )

    missing = [cid for cid in req_set if cid not in names_map]
    if missing:
        raise ValueError(f"Requested vehicle_classes IDs {missing} missing from model metadata.")
    return sorted(req_set)


def remap_letterbox_box(
    box: tuple[float, float, float, float],
    *,
    orig_hw: tuple[int, int],
    net_hw: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Remap a bounding box from letterboxed/padded network coordinates back to original pixels."""
    oh, ow = orig_hw
    nh, nw = net_hw
    scale = min(nw / float(ow), nh / float(oh))
    pad_x = (nw - ow * scale) / 2.0
    pad_y = (nh - oh * scale) / 2.0
    x1, y1, x2, y2 = box
    ox1 = max(0.0, min(float(ow), (x1 - pad_x) / scale))
    oy1 = max(0.0, min(float(oh), (y1 - pad_y) / scale))
    ox2 = max(0.0, min(float(ow), (x2 - pad_x) / scale))
    oy2 = max(0.0, min(float(oh), (y2 - pad_y) / scale))
    return ox1, oy1, ox2, oy2


def _box_iou_int(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / float(union) if union > 0 else 0.0


def _dedupe_plates_nms(plates: list[PlateDetection], iou_thresh: float) -> list[PlateDetection]:
    """Suppress duplicate detections of the same physical plate across overlapping crops."""
    ordered = sorted(plates, key=lambda p: p.conf, reverse=True)
    kept: list[PlateDetection] = []
    for p in ordered:
        if any(_box_iou_int(p.bbox, k.bbox) >= iou_thresh for k in kept):
            continue
        kept.append(p)
    return kept


def map_vehicle_label(cls_name: str | None, cls_id: int) -> str:
    """Normalize a COCO or UVH-26 class name into an Indian dashboard label."""
    if cls_name:
        key = cls_name.strip().lower()
        if key in INDIAN_CLASS_NAME_MAP:
            return INDIAN_CLASS_NAME_MAP[key]
    return COCO_VEHICLE_LABELS.get(cls_id, "OTHER")


@dataclass
class VehicleDetection:
    track_id: int
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    cls_id: int
    label: str
    conf: float
    in_zone: bool = False


@dataclass
class PlateDetection:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in full-frame coords
    conf: float
    source: str  # "yolo" | "heuristic"
    cls_name: str = "plate_one_line"  # "plate_one_line" | "plate_two_line"


def _plate_vehicle_containment(
    plate_box: tuple[int, int, int, int],
    vehicle_box: tuple[int, int, int, int],
) -> float:
    """Fraction of the plate box area contained inside the vehicle box."""
    px1, py1, px2, py2 = plate_box
    vx1, vy1, vx2, vy2 = vehicle_box
    ix1, iy1 = max(px1, vx1), max(py1, vy1)
    ix2, iy2 = min(px2, vx2), min(py2, vy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    parea = max((px2 - px1) * (py2 - py1), 1)
    return inter / float(parea)


def assign_plates_to_vehicles(
    plates: list[PlateDetection],
    vehicles: list[VehicleDetection],
    min_containment: float = 0.50,
    nms_iou_thresh: float = 0.55,
) -> dict[int, PlateDetection]:
    """Globally assign each plate box to AT MOST ONE vehicle (strict 1-to-1).

    Deduplicates overlapping crop detections via NMS first, then prioritizes highest
    plate-in-vehicle containment and confidence so no plate box is duplicated.
    """
    unique_plates = _dedupe_plates_nms(plates, nms_iou_thresh) if plates else []
    pairs: list[tuple[float, float, int, int]] = []
    for p_idx, plate in enumerate(unique_plates):
        for v_idx, veh in enumerate(vehicles):
            cont = _plate_vehicle_containment(plate.bbox, veh.bbox)
            if cont >= min_containment:
                pairs.append((cont, plate.conf, p_idx, v_idx))

    pairs.sort(key=lambda t: (t[0], t[1]), reverse=True)
    used_plates: set[int] = set()
    used_vehicles: set[int] = set()
    assigned: dict[int, PlateDetection] = {}

    for _cont, _conf, p_idx, v_idx in pairs:
        if p_idx in used_plates or v_idx in used_vehicles:
            continue
        used_plates.add(p_idx)
        used_vehicles.add(v_idx)
        assigned[vehicles[v_idx].track_id] = unique_plates[p_idx]

    return assigned


class VehicleAndPlateDetector:
    """Runs full-frame YOLO vehicle tracking (BoT-SORT) and plate localization."""

    def __init__(
        self,
        vehicle_model_path: str = "yolo11n.pt",
        vehicle_classes: list[int] | None = None,
        vehicle_conf: float = 0.35,
        vehicle_iou: float = 0.45,
        tracker_cfg: str = "botsort.yaml",
        plate_model_path: str | None = "models/indian_plate_yolo.pt",
        plate_conf: float = 0.30,
        plate_imgsz: int = 640,
        plate_mode: str = "full_frame",
        plate_min_width: int = 48,
        plate_min_height: int = 16,
        debug_heuristic: bool = False,
    ) -> None:
        from ultralytics import YOLO

        if plate_mode not in ("full_frame", "per_vehicle"):
            raise ValueError(f"Unsupported plate_mode '{plate_mode}'. Use 'full_frame' or 'per_vehicle'.")

        self.vehicle_classes = vehicle_classes
        self.vehicle_conf = vehicle_conf
        self.vehicle_iou = vehicle_iou
        self.tracker_cfg = tracker_cfg
        self.plate_conf = plate_conf
        self.plate_imgsz = plate_imgsz
        self.plate_mode = plate_mode
        self.plate_min_width = plate_min_width
        self.plate_min_height = plate_min_height
        self.debug_heuristic = debug_heuristic

        logger.info("Loading vehicle detector: %s", vehicle_model_path)
        self.vehicle_model = YOLO(vehicle_model_path)
        names = getattr(self.vehicle_model, "names", None)
        if isinstance(names, (dict, list, tuple)):
            self.vehicle_classes = resolve_vehicle_class_ids(names, self.vehicle_classes)

        self.plate_model = None
        if plate_model_path and Path(plate_model_path).exists():
            logger.info("Loading custom Indian plate detector: %s", plate_model_path)
            self.plate_model = YOLO(plate_model_path)
        elif self.debug_heuristic:
            logger.warning(
                "Using --debug-heuristic edge-based plate localizer (no plate YOLO model loaded)."
            )
        else:
            raise FileNotFoundError(
                f"Plate detector model not found: '{plate_model_path}'. "
                "Provide a trained plate YOLO model or pass --debug-heuristic explicitly."
            )

    def _model_class_name(self, model, cls_id: int, default_map: dict[int, str] | None = None) -> str | None:
        names = getattr(model, "names", None)
        if isinstance(names, dict) and cls_id in names:
            return str(names[cls_id])
        if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
            return str(names[cls_id])
        if default_map and cls_id in default_map:
            return default_map[cls_id]
        return None

    def detect_and_track_vehicles(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Detect and track vehicles across the full frame with BoT-SORT (fail-fast)."""
        kwargs: dict = {
            "persist": True,
            "tracker": self.tracker_cfg,
            "conf": self.vehicle_conf,
            "iou": self.vehicle_iou,
            "verbose": False,
        }
        if self.vehicle_classes is not None:
            kwargs["classes"] = self.vehicle_classes

        results = self.vehicle_model.track(frame, **kwargs)
        detections: list[VehicleDetection] = []
        if not results:
            return detections

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return detections

        if r.boxes.id is None:
            raise RuntimeError(
                f"Tracker '{self.tracker_cfg}' returned detections without track IDs. "
                "Refusing to invent synthetic IDs."
            )

        boxes_xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        ids = r.boxes.id.cpu().numpy().astype(int)

        h, w = frame.shape[:2]
        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[i]
            x1 = max(0, min(w - 1, int(x1)))
            y1 = max(0, min(h - 1, int(y1)))
            x2 = max(x1 + 1, min(w, int(x2)))
            y2 = max(y1 + 1, min(h, int(y2)))
            cls_id = int(cls_ids[i])
            raw_name = self._model_class_name(self.vehicle_model, cls_id)
            label = map_vehicle_label(raw_name, cls_id)
            detections.append(
                VehicleDetection(
                    track_id=int(ids[i]),
                    bbox=(x1, y1, x2, y2),
                    cls_id=cls_id,
                    label=label,
                    conf=float(confs[i]),
                )
            )
        return detections

    def detect_plates_full_frame(self, frame: np.ndarray) -> list[PlateDetection]:
        """Run the plate detector once on the full frame (requires YOLO plate model)."""
        if self.plate_model is None:
            if self.debug_heuristic:
                raise RuntimeError(
                    "Heuristic localizer only runs per vehicle; set plate_mode='per_vehicle' with --debug-heuristic."
                )
            raise RuntimeError("No plate model loaded.")

        res = self.plate_model.predict(
            frame,
            conf=self.plate_conf,
            imgsz=self.plate_imgsz,
            verbose=False,
        )
        plates: list[PlateDetection] = []
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return plates

        boxes = res[0].boxes.xyxy.cpu().numpy()
        confs = res[0].boxes.conf.cpu().numpy()
        cls_ids = res[0].boxes.cls.cpu().numpy().astype(int)
        h, w = frame.shape[:2]

        for i in range(len(boxes)):
            px1, py1, px2, py2 = boxes[i]
            x1 = max(0, min(w - 1, int(px1)))
            y1 = max(0, min(h - 1, int(py1)))
            x2 = max(x1 + 1, min(w, int(px2)))
            y2 = max(y1 + 1, min(h, int(py2)))
            if (x2 - x1) < self.plate_min_width or (y2 - y1) < self.plate_min_height:
                continue
            cls_name = self._model_class_name(self.plate_model, int(cls_ids[i]), PLATE_CLASS_NAMES)
            plates.append(
                PlateDetection(
                    bbox=(x1, y1, x2, y2),
                    conf=float(confs[i]),
                    source="yolo",
                    cls_name=cls_name or "plate_one_line",
                )
            )
        return plates

    def detect_plate_in_vehicle(
        self,
        frame: np.ndarray,
        vehicle_bbox: tuple[int, int, int, int],
    ) -> PlateDetection | None:
        """Locate the best license plate box inside a vehicle bounding box."""
        vx1, vy1, vx2, vy2 = vehicle_bbox
        roi = frame[vy1:vy2, vx1:vx2]
        if roi.size == 0 or roi.shape[0] < 32 or roi.shape[1] < 48:
            return None

        if self.plate_model is not None:
            res = self.plate_model.predict(
                roi,
                conf=self.plate_conf,
                imgsz=self.plate_imgsz,
                verbose=False,
            )
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                boxes = res[0].boxes.xyxy.cpu().numpy()
                confs = res[0].boxes.conf.cpu().numpy()
                cls_ids = res[0].boxes.cls.cpu().numpy().astype(int)
                best_i = int(np.argmax(confs))
                px1, py1, px2, py2 = boxes[best_i]
                pw, ph = px2 - px1, py2 - py1
                if pw >= self.plate_min_width and ph >= self.plate_min_height:
                    cls_name = self._model_class_name(
                        self.plate_model, int(cls_ids[best_i]), PLATE_CLASS_NAMES
                    )
                    return PlateDetection(
                        bbox=(int(vx1 + px1), int(vy1 + py1), int(vx1 + px2), int(vy1 + py2)),
                        conf=float(confs[best_i]),
                        source="yolo",
                        cls_name=cls_name or "plate_one_line",
                    )
            return None

        if not self.debug_heuristic:
            raise RuntimeError("No plate model loaded and debug_heuristic is disabled.")

        return self._heuristic_plate_localizer(roi, vx1, vy1)

    def detect_and_assign_plates(
        self,
        frame: np.ndarray,
        vehicles: list[VehicleDetection],
    ) -> dict[int, PlateDetection]:
        """Return a strict 1-to-1 map `{track_id: PlateDetection}` using the configured mode."""
        if not vehicles:
            return {}
        if self.plate_mode == "full_frame" and self.plate_model is not None:
            plates = self.detect_plates_full_frame(frame)
            return assign_plates_to_vehicles(plates, vehicles)

        # per_vehicle mode still runs through global 1-to-1 assignment so no box is duplicated
        candidates: list[PlateDetection] = []
        for v in vehicles:
            pdet = self.detect_plate_in_vehicle(frame, v.bbox)
            if pdet is not None:
                candidates.append(pdet)
        return assign_plates_to_vehicles(candidates, vehicles)

    def _heuristic_plate_localizer(
        self,
        vehicle_roi: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> PlateDetection | None:
        """Debug-only morphological + vertical-edge plate localizer for Indian plates."""
        rh, rw = vehicle_roi.shape[:2]
        search_top = int(rh * 0.35)
        sub = vehicle_roi[search_top:, :]
        if sub.size == 0 or sub.shape[0] < 20 or sub.shape[1] < 40:
            return None

        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 5, 25, 25)
        grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = cv2.convertScaleAbs(grad_x)
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel_w = max(9, min(21, int(sub.shape[1] * 0.08)))
        kernel_h = max(3, min(7, int(sub.shape[0] * 0.06)))
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, rect_kernel)
        closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_cand: PlateDetection | None = None
        best_score = 0.0

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < self.plate_min_width or ch < self.plate_min_height:
                continue
            if cw > rw * 0.72 or ch > rh * 0.40:
                continue

            aspect = cw / float(ch)
            if not (1.25 <= aspect <= 6.0):
                continue

            area_ratio = (cw * ch) / float(max(rw * rh, 1))
            if area_ratio < 0.004 or area_ratio > 0.14:
                continue

            fill_ratio = cv2.contourArea(cnt) / float(max(cw * ch, 1))
            if fill_ratio < 0.38:
                continue

            edge_density = float(np.mean(grad_x[y : y + ch, x : x + cw])) / 255.0
            aspect_score = 1.0 - min(abs(aspect - 4.0) / 3.0, abs(aspect - 1.8) / 2.2) * 0.45
            cx = (x + cw * 0.5) / float(rw)
            center_score = 1.0 - min(1.0, abs(cx - 0.5) * 1.4)
            score = edge_density * 0.5 + aspect_score * 0.3 + center_score * 0.2

            if score > best_score:
                best_score = score
                pad_x = max(2, int(cw * 0.06))
                pad_y = max(2, int(ch * 0.10))
                px1 = max(0, x - pad_x)
                py1 = max(0, search_top + y - pad_y)
                px2 = min(rw, x + cw + pad_x)
                py2 = min(rh, search_top + y + ch + pad_y)
                cls_name = "plate_two_line" if (ch / float(cw)) >= 0.38 else "plate_one_line"
                best_cand = PlateDetection(
                    bbox=(offset_x + px1, offset_y + py1, offset_x + px2, offset_y + py2),
                    conf=min(0.85, max(0.30, score * 1.1)),
                    source="heuristic",
                    cls_name=cls_name,
                )

        return best_cand
