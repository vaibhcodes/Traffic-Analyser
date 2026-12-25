"""Vehicle Detection (YOLO), Tracking (BoT-SORT), and License Plate Localization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

COCO_VEHICLE_LABELS: dict[int, str] = {
    2: "CAR",
    3: "BIKE",
    5: "BUS",
    7: "TRUCK",
}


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
        plate_min_width: int = 48,
        plate_min_height: int = 16,
    ) -> None:
        from ultralytics import YOLO

        self.vehicle_classes = vehicle_classes or [2, 3, 5, 7]
        self.vehicle_conf = vehicle_conf
        self.vehicle_iou = vehicle_iou
        self.tracker_cfg = tracker_cfg
        self.plate_conf = plate_conf
        self.plate_min_width = plate_min_width
        self.plate_min_height = plate_min_height

        logger.info("Loading vehicle detector: %s", vehicle_model_path)
        self.vehicle_model = YOLO(vehicle_model_path)

        self.plate_model = None
        if plate_model_path and Path(plate_model_path).exists():
            logger.info("Loading custom Indian plate detector: %s", plate_model_path)
            self.plate_model = YOLO(plate_model_path)
        else:
            logger.info(
                "Custom plate model '%s' not found; using morphological OpenCV fallback localizer.",
                plate_model_path,
            )

        self._fallback_next_id = 1

    def detect_and_track_vehicles(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Detect and track vehicles across the full frame with BoT-SORT."""
        try:
            results = self.vehicle_model.track(
                frame,
                persist=True,
                tracker=self.tracker_cfg,
                classes=self.vehicle_classes,
                conf=self.vehicle_conf,
                iou=self.vehicle_iou,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("Tracker '%s' failed (%s); falling back to plain predict.", self.tracker_cfg, exc)
            results = self.vehicle_model.predict(
                frame,
                classes=self.vehicle_classes,
                conf=self.vehicle_conf,
                iou=self.vehicle_iou,
                verbose=False,
            )

        detections: list[VehicleDetection] = []
        if not results:
            return detections

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return detections

        boxes_xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else None

        h, w = frame.shape[:2]
        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[i]
            x1 = max(0, min(w - 1, int(x1)))
            y1 = max(0, min(h - 1, int(y1)))
            x2 = max(x1 + 1, min(w, int(x2)))
            y2 = max(y1 + 1, min(h, int(y2)))
            cls_id = int(cls_ids[i])
            if ids is not None:
                tid = int(ids[i])
            else:
                tid = self._fallback_next_id
                self._fallback_next_id += 1
            detections.append(
                VehicleDetection(
                    track_id=tid,
                    bbox=(x1, y1, x2, y2),
                    cls_id=cls_id,
                    label=COCO_VEHICLE_LABELS.get(cls_id, "VEHICLE"),
                    conf=float(confs[i]),
                )
            )
        return detections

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
            res = self.plate_model.predict(roi, conf=self.plate_conf, verbose=False)
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                boxes = res[0].boxes.xyxy.cpu().numpy()
                confs = res[0].boxes.conf.cpu().numpy()
                best_i = int(np.argmax(confs))
                px1, py1, px2, py2 = boxes[best_i]
                pw, ph = px2 - px1, py2 - py1
                if pw >= self.plate_min_width and ph >= self.plate_min_height:
                    return PlateDetection(
                        bbox=(int(vx1 + px1), int(vy1 + py1), int(vx1 + px2), int(vy1 + py2)),
                        conf=float(confs[best_i]),
                        source="yolo",
                    )
            return None

        return self._heuristic_plate_localizer(roi, vx1, vy1)

    def _heuristic_plate_localizer(
        self,
        vehicle_roi: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> PlateDetection | None:
        """Fallback morphological + vertical-edge plate localizer for Indian plates.

        Works without a custom plate YOLO model by searching the lower 65% of the vehicle
        for high-contrast rectangular text bands matching single-line or two-line Indian aspect ratios.
        """
        rh, rw = vehicle_roi.shape[:2]
        search_top = int(rh * 0.35)
        sub = vehicle_roi[search_top:, :]
        if sub.size == 0 or sub.shape[0] < 20 or sub.shape[1] < 40:
            return None

        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        # Mild blur suppresses road texture noise while preserving vertical character strokes
        blur = cv2.bilateralFilter(gray, 5, 25, 25)

        # Vertical edges highlight tightly spaced alphanumeric characters
        grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        grad_x = cv2.convertScaleAbs(grad_x)
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Horizontal close merges characters into a single plate blob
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
            # Single-line Indian plates: ~3.2..5.5 | Two-line Indian plates: ~1.3..2.5
            if not (1.25 <= aspect <= 6.0):
                continue

            area_ratio = (cw * ch) / float(max(rw * rh, 1))
            if area_ratio < 0.004 or area_ratio > 0.14:
                continue

            fill_ratio = cv2.contourArea(cnt) / float(max(cw * ch, 1))
            if fill_ratio < 0.38:
                continue

            edge_density = float(np.mean(grad_x[y : y + ch, x : x + cw])) / 255.0
            # Prefer typical single-line Indian aspect (~4.0) or two-line (~1.8)
            aspect_score = 1.0 - min(abs(aspect - 4.0) / 3.0, abs(aspect - 1.8) / 2.2) * 0.45
            # Slight preference for horizontally centered, lower-half plates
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
                best_cand = PlateDetection(
                    bbox=(offset_x + px1, offset_y + py1, offset_x + px2, offset_y + py2),
                    conf=min(0.85, max(0.30, score * 1.1)),
                    source="heuristic",
                )

        return best_cand
