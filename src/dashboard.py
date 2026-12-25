"""ANPR Control Center Dashboard Renderer (OpenCV).

Recreates the sleek dark-mode split-screen Control Center layout tailored for
Indian Number Plates:
  - Left panel: Live CCTV feed with full-frame vehicle boxes, cyan monitoring zone,
    yellow `?` READING badges, and green LOCKED badges.
  - Right sidebar: Header with LIVE badge & timer, 3 KPI cards (PLATES READ, NO READ,
    IN ZONE), zoomed PLATE CAPTURE box with cyan corner brackets, stylized IND plate
    display (white/yellow/green/black by category), segmented confidence bar,
    RECENT DETECTIONS thumbnail log, and footer engine status bar.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .detector import VehicleDetection
from .voting import TrackState

# BGR Color palette matching the Control Center dark theme
BG_DARK = (20, 16, 12)
CARD_BG = (32, 26, 20)
CARD_BORDER = (60, 50, 40)
CYAN = (230, 210, 40)
GREEN = (120, 220, 80)
RED = (75, 75, 240)
BLUE = (245, 165, 50)
YELLOW = (40, 210, 245)
TEXT_WHITE = (242, 244, 248)
TEXT_MUTED = (155, 160, 170)
IND_BLUE = (180, 75, 15)

VEHICLE_TAG_COLORS: dict[str, tuple[int, int, int]] = {
    "AUTO": (40, 190, 240),     # Auto-rickshaw (amber/yellow-green accent)
    "TEMPO": (60, 160, 235),
    "LCV": (185, 130, 50),
    "MINIBUS": (210, 115, 70),
    "VAN": (195, 150, 60),
    "BIKE": (140, 195, 65),
    "CYCLE": (130, 185, 110),
    "BUS": (200, 110, 160),
    "TRUCK": (165, 105, 210),
    "CAR": (220, 145, 45),
    "OTHER": (120, 120, 130),
}


@dataclass
class RecentDetectionItem:
    track_id: int
    plate_text: str  # formatted or "NO READ"
    vehicle_type: str
    timestamp_str: str
    confidence: float
    success: bool
    plate_category: str
    is_valid_indian: bool = False
    crop: np.ndarray | None = None


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = -1,
    radius: int = 8,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness == -1:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)


def _format_timer(seconds: float) -> str:
    secs = max(0, int(seconds))
    return f"{secs // 60:02d}:{secs % 60:02d}"


def _plate_colors(category: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return (background_bgr, text_bgr) for authentic Indian HSRP plates."""
    cat = (category or "PRIVATE").upper()
    if cat == "COMMERCIAL":
        return (35, 205, 245), (18, 18, 18)  # Yellow bg, black text
    if cat == "EV":
        return (75, 165, 45), (250, 250, 250)  # Green bg, white text
    if cat == "RENTAL":
        return (28, 28, 28), (40, 210, 245)  # Black bg, yellow text
    if cat == "TEMP":
        return (45, 50, 210), (250, 250, 250)  # Red bg, white text
    return (242, 244, 246), (18, 18, 18)  # White private bg, black text


class ANPRDashboardRenderer:
    """Renders the 1920x1080 ANPR Control Center frame."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        sidebar_width: int = 480,
        engine_label: str = "CUSTOM INDIAN OCR",
        max_recent_items: int = 5,
    ) -> None:
        self.width = width
        self.height = height
        self.sidebar_width = sidebar_width
        self.video_width = width - sidebar_width
        self.engine_label = engine_label
        self.recent: deque[RecentDetectionItem] = deque(maxlen=max_recent_items)

        self.plates_read_count = 0
        self.review_count = 0
        self.no_read_count = 0
        self.total_events = 0

        # Active spotlight state (last updated/locked vehicle inside zone)
        self.spot_crop: np.ndarray | None = None
        self.spot_text: str = "WAITING..."
        self.spot_formatted: str = "-- -- -- ----"
        self.spot_conf: float = 0.0
        self.spot_frame_conf: float = 0.0
        self.spot_frame_text: str = ""
        self.spot_reads: int = 0
        self.spot_status: str = "IDLE"
        self.spot_vehicle: str = "VEHICLE"
        self.spot_category: str = "PRIVATE"
        self.spot_is_valid_indian: bool = False

    def record_closed_track(self, st: TrackState, elapsed_sec: float) -> None:
        ts = _format_timer(elapsed_sec)
        self.total_events += 1
        is_valid = st.status == "LOCKED" and st.format_type != "UNKNOWN" and bool(st.voted_text)
        if is_valid:
            self.plates_read_count += 1
            item = RecentDetectionItem(
                track_id=st.track_id,
                plate_text=st.voted_text,
                vehicle_type=st.vehicle_type,
                timestamp_str=ts,
                confidence=st.voted_confidence,
                success=True,
                plate_category=st.plate_category,
                is_valid_indian=True,
                crop=st.best_crop.copy() if st.best_crop is not None else None,
            )
        elif st.status == "REVIEW":
            self.review_count += 1
            item = RecentDetectionItem(
                track_id=st.track_id,
                plate_text=st.voted_text or "REVIEW",
                vehicle_type=st.vehicle_type,
                timestamp_str=ts,
                confidence=st.voted_confidence,
                success=False,
                plate_category=st.plate_category,
                is_valid_indian=False,
                crop=st.best_crop.copy() if st.best_crop is not None else None,
            )
        else:
            self.no_read_count += 1
            item = RecentDetectionItem(
                track_id=st.track_id,
                plate_text="NO READ",
                vehicle_type=st.vehicle_type,
                timestamp_str=ts,
                confidence=0.0,
                success=False,
                plate_category=st.plate_category,
                is_valid_indian=False,
                crop=st.best_crop.copy() if st.best_crop is not None else None,
            )
        self.recent.appendleft(item)

    def update_spotlight(self, st: TrackState) -> None:
        if st.best_crop is not None:
            self.spot_crop = st.best_crop
        self.spot_vehicle = st.vehicle_type
        self.spot_status = st.status
        self.spot_category = st.plate_category
        self.spot_is_valid_indian = st.status == "LOCKED" and st.format_type != "UNKNOWN"
        self.spot_reads = len(st.observations)
        self.spot_frame_text = st.best_frame_text or st.voted_text
        self.spot_frame_conf = st.best_frame_conf or st.voted_confidence
        if st.voted_text:
            self.spot_text = st.voted_text
            self.spot_formatted = st.voted_formatted or st.voted_text
            self.spot_conf = st.voted_confidence

    def render(
        self,
        frame: np.ndarray,
        vehicles: list[VehicleDetection],
        tracks: dict[int, TrackState],
        zone_rect_px: tuple[int, int, int, int],
        in_zone_count: int,
        elapsed_sec: float,
        draw_all_vehicles: bool = True,
        show_track_id: bool = False,
        is_live: bool = False,
    ) -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), BG_DARK, dtype=np.uint8)

        # ---- 1. Left Video Feed ----
        annotated = frame.copy()
        zx1, zy1, zx2, zy2 = zone_rect_px
        cv2.rectangle(annotated, (zx1, zy1), (zx2, zy2), CYAN, 3)

        for v in vehicles:
            x1, y1, x2, y2 = v.bbox
            if not draw_all_vehicles and not v.in_zone:
                continue
            box_color = (240, 175, 70) if not v.in_zone else (245, 200, 90)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

            lbl = f"{v.label} #{v.track_id}" if show_track_id else v.label
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly1 = max(0, y1 - th - 10)
            tag_color = VEHICLE_TAG_COLORS.get(v.label, (220, 145, 45))
            cv2.rectangle(annotated, (x1, ly1), (x1 + tw + 12, ly1 + th + 10), tag_color, -1)
            cv2.putText(
                annotated,
                lbl,
                (x1 + 6, ly1 + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Plate status badge inside monitoring zone
            st = tracks.get(v.track_id)
            if v.in_zone and st is not None and st.voted_text:
                is_locked = st.status == "LOCKED"
                badge_bg = GREEN if is_locked else YELLOW
                badge_txt = st.voted_text if is_locked else f"{st.voted_text}?"
                (bw, bh), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
                bx = x1 + max(0, (x2 - x1 - bw) // 2)
                by = max(y1 + bh + 12, y2 - 22)
                cv2.rectangle(
                    annotated,
                    (bx - 10, by - bh - 10),
                    (bx + bw + 10, by + 10),
                    badge_bg,
                    -1,
                )
                cv2.putText(
                    annotated,
                    badge_txt,
                    (bx, by),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (15, 20, 15),
                    2,
                    cv2.LINE_AA,
                )

        # Fit video nicely into left panel (preserving aspect ratio)
        fh, fw = annotated.shape[:2]
        scale = min(self.video_width / float(fw), self.height / float(fh))
        nw, nh = int(fw * scale), int(fh * scale)
        resized = cv2.resize(annotated, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = (self.video_width - nw) // 2
        oy = (self.height - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        # Subtle title watermark on video top-left
        feed_label = "INDIAN ANPR  |  LIVE STREAM" if is_live else "INDIAN ANPR  |  FILE PLAYBACK"
        cv2.putText(
            canvas,
            feed_label,
            (22, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )

        # ---- 2. Right Sidebar Control Center ----
        sx = self.video_width
        sw = self.sidebar_width
        cv2.line(canvas, (sx, 0), (sx, self.height), CARD_BORDER, 2)
        self._draw_sidebar(canvas, sx, sw, in_zone_count, elapsed_sec, is_live=is_live)
        return canvas

    def _draw_sidebar(
        self,
        canvas: np.ndarray,
        sx: int,
        sw: int,
        in_zone_count: int,
        elapsed_sec: float,
        *,
        is_live: bool = False,
    ) -> None:
        pad = 22
        x1 = sx + pad
        x2 = sx + sw - pad
        cw = x2 - x1

        # Header
        _draw_rounded_rect(canvas, (x1, 22), (x1 + 48, 70), BLUE, -1, radius=10)
        cv2.putText(canvas, "IN", (x1 + 9, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "ANPR  CONTROL CENTER", (x1 + 60, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.72, TEXT_WHITE, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Indian Number Plate Recognition", (x1 + 60, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)

        # Source pill (LIVE only for live sources!) & timer
        if is_live:
            _draw_rounded_rect(canvas, (x2 - 86, 20), (x2, 46), (38, 28, 78), -1, radius=12)
            cv2.circle(canvas, (x2 - 68, 33), 5, RED, -1)
            cv2.putText(canvas, "LIVE", (x2 - 56, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 140, 255), 2, cv2.LINE_AA)
        else:
            _draw_rounded_rect(canvas, (x2 - 86, 20), (x2, 46), (42, 46, 54), -1, radius=12)
            cv2.putText(canvas, "FILE", (x2 - 62, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_MUTED, 2, cv2.LINE_AA)
        cv2.putText(canvas, _format_timer(elapsed_sec), (x2 - 66, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_WHITE, 2, cv2.LINE_AA)

        # 4 KPI Cards (READ / REVIEW / NO READ / IN ZONE)
        ky1, ky2 = 92, 178
        gap = 8
        kw = (cw - 3 * gap) // 4
        kpis = [
            ("READ", str(self.plates_read_count), GREEN),
            ("REVIEW", str(self.review_count), YELLOW),
            ("NO READ", str(self.no_read_count), RED),
            ("IN ZONE", str(in_zone_count), BLUE),
        ]
        for idx, (label, value, color) in enumerate(kpis):
            kx1 = x1 + idx * (kw + gap)
            kx2 = kx1 + kw
            _draw_rounded_rect(canvas, (kx1, ky1), (kx2, ky2), CARD_BG, -1, radius=10)
            _draw_rounded_rect(canvas, (kx1, ky1), (kx2, ky2), CARD_BORDER, 1, radius=10)
            cv2.putText(canvas, label, (kx1 + 8, ky1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.line(canvas, (kx1 + 10, ky1 + 42), (kx1 + 10, ky1 + 72), color, 3)
            cv2.putText(canvas, value, (kx1 + 20, ky1 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.92, TEXT_WHITE, 2, cv2.LINE_AA)

        # PLATE CAPTURE Card
        py1, py2 = 200, 445
        _draw_rounded_rect(canvas, (x1, py1), (x2, py2), CARD_BG, -1, radius=12)
        _draw_rounded_rect(canvas, (x1, py1), (x2, py2), CARD_BORDER, 1, radius=12)
        cv2.putText(canvas, "PLATE CAPTURE", (x1 + 16, py1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_MUTED, 1, cv2.LINE_AA)

        # Status pills
        pill_color = GREEN if self.spot_status == "LOCKED" else (YELLOW if self.spot_status == "READING" else TEXT_MUTED)
        _draw_rounded_rect(canvas, (x2 - 190, py1 + 12), (x2 - 104, py1 + 38), (45, 55, 65), -1, radius=10)
        cv2.putText(canvas, self.spot_vehicle[:8], (x2 - 178, py1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, BLUE, 1, cv2.LINE_AA)
        _draw_rounded_rect(canvas, (x2 - 96, py1 + 12), (x2 - 12, py1 + 38), (38, 48, 38), -1, radius=10)
        cv2.putText(canvas, self.spot_status[:7], (x2 - 86, py1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, pill_color, 1, cv2.LINE_AA)

        # Zoomed plate crop region with cyan corner brackets
        cx1, cy1, cx2, cy2 = x1 + 38, py1 + 52, x2 - 38, py2 - 48
        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (18, 22, 26), -1)
        if self.spot_crop is not None and self.spot_crop.size > 0:
            ch, cw_img = self.spot_crop.shape[:2]
            sc = min((cx2 - cx1 - 8) / float(cw_img), (cy2 - cy1 - 8) / float(ch))
            tw, th = max(1, int(cw_img * sc)), max(1, int(ch * sc))
            crop_r = cv2.resize(self.spot_crop, (tw, th), interpolation=cv2.INTER_CUBIC)
            ox = cx1 + (cx2 - cx1 - tw) // 2
            oy = cy1 + (cy2 - cy1 - th) // 2
            canvas[oy : oy + th, ox : ox + tw] = crop_r
        else:
            cv2.putText(canvas, "NO PLATE IN ZONE", (cx1 + 88, (cy1 + cy2) // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, TEXT_MUTED, 1, cv2.LINE_AA)

        # Cyan corner brackets
        bl = 18
        for (px, py, dx, dy) in [
            (cx1 - 8, cy1 - 8, 1, 1),
            (cx2 + 8, cy1 - 8, -1, 1),
            (cx1 - 8, cy2 + 8, 1, -1),
            (cx2 + 8, cy2 + 8, -1, -1),
        ]:
            cv2.line(canvas, (px, py), (px + dx * bl, py), CYAN, 2)
            cv2.line(canvas, (px, py), (px, py + dy * bl), CYAN, 2)

        sub_txt = f"{self.spot_frame_text}   {int(self.spot_frame_conf * 100)}%" if self.spot_frame_text else "Monitoring zone active"
        cv2.putText(canvas, sub_txt, (cx1 + 8, py2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, GREEN if self.spot_frame_text else TEXT_MUTED, 1, cv2.LINE_AA)

        # RECOGNIZED NUMBER Card (Authentic Indian HSRP styling)
        ry1, ry2 = 466, 622
        _draw_rounded_rect(canvas, (x1, ry1), (x2, ry2), CARD_BG, -1, radius=12)
        _draw_rounded_rect(canvas, (x1, ry1), (x2, ry2), CARD_BORDER, 1, radius=12)
        cv2.putText(canvas, "RECOGNIZED NUMBER", (x1 + 16, ry1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_MUTED, 1, cv2.LINE_AA)

        # Use authentic blue IND strip ONLY for validated Indian plates!
        px1, py_p1, px2, py_p2 = x1 + 18, ry1 + 42, x2 - 18, ry1 + 106
        if self.spot_is_valid_indian:
            plate_bg, plate_fg = _plate_colors(self.spot_category)
            _draw_rounded_rect(canvas, (px1, py_p1), (px2, py_p2), plate_bg, -1, radius=8)
            _draw_rounded_rect(canvas, (px1, py_p1), (px2, py_p2), (100, 100, 100), 2, radius=8)
            _draw_rounded_rect(canvas, (px1 + 2, py_p1 + 2), (px1 + 44, py_p2 - 2), IND_BLUE, -1, radius=6)
            cv2.circle(canvas, (px1 + 23, py_p1 + 22), 7, (235, 225, 190), 1)
            cv2.putText(canvas, "IND", (px1 + 10, py_p2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            disp_plate = self.spot_formatted
            text_offset = 48
        else:
            _draw_rounded_rect(canvas, (px1, py_p1), (px2, py_p2), (38, 38, 44), -1, radius=8)
            _draw_rounded_rect(canvas, (px1, py_p1), (px2, py_p2), YELLOW if self.spot_status == "REVIEW" else CARD_BORDER, 2, radius=8)
            plate_fg = YELLOW if self.spot_status == "REVIEW" else TEXT_MUTED
            disp_plate = self.spot_text if self.spot_status in ("REVIEW", "READING") else "-- -- -- ----"
            text_offset = 8

        (pw, ph), _ = cv2.getTextSize(disp_plate, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 3)
        ptx = px1 + text_offset + max(4, (px2 - px1 - text_offset - 4 - pw) // 2)
        pty = py_p1 + (py_p2 - py_p1 + ph) // 2 - 2
        cv2.putText(canvas, disp_plate, (ptx, pty), cv2.FONT_HERSHEY_SIMPLEX, 1.05, plate_fg, 3, cv2.LINE_AA)

        # Segmented confidence bar
        cv2.putText(canvas, "CONFIDENCE", (x1 + 18, ry2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
        segs = 20
        filled = round(self.spot_conf * segs)
        bar_x = x1 + 112
        for i in range(segs):
            seg_c = GREEN if i < filled else (55, 50, 45)
            cv2.rectangle(canvas, (bar_x + i * 10, ry2 - 31), (bar_x + i * 10 + 7, ry2 - 17), seg_c, -1)
        meta_txt = f"{int(self.spot_conf * 100)}%   {self.spot_reads} reads"
        cv2.putText(canvas, meta_txt, (bar_x + segs * 10 + 10, ry2 - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_WHITE, 1, cv2.LINE_AA)

        # RECENT DETECTIONS
        dy = 656
        cv2.putText(canvas, "RECENT DETECTIONS", (x1 + 4, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{self.total_events} total", (x2 - 66, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = dy + 16
        row_h = 68
        for item in list(self.recent)[:5]:
            _draw_rounded_rect(canvas, (x1, row_y), (x2, row_y + row_h), CARD_BG, -1, radius=10)
            _draw_rounded_rect(canvas, (x1, row_y), (x2, row_y + row_h), CARD_BORDER, 1, radius=10)
            # Thumbnail
            tx1, ty1, tx2, ty2 = x1 + 10, row_y + 10, x1 + 102, row_y + row_h - 10
            cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (20, 20, 20), -1)
            if item.crop is not None and item.crop.size > 0:
                th_crop = cv2.resize(item.crop, (tx2 - tx1, ty2 - ty1), interpolation=cv2.INTER_AREA)
                canvas[ty1:ty2, tx1:tx2] = th_crop
            txt_c = TEXT_WHITE if item.success else RED
            cv2.putText(canvas, item.plate_text, (tx2 + 14, row_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, txt_c, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{item.vehicle_type}  |  {item.timestamp_str}", (tx2 + 14, row_y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

            # Badge
            b_txt = f"{int(item.confidence * 100)}%" if item.success else "FAIL"
            b_bg = (35, 65, 35) if item.success else (35, 30, 75)
            b_fg = GREEN if item.success else RED
            _draw_rounded_rect(canvas, (x2 - 74, row_y + 20), (x2 - 12, row_y + 48), b_bg, -1, radius=12)
            cv2.putText(canvas, b_txt, (x2 - 62, row_y + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.46, b_fg, 2, cv2.LINE_AA)
            row_y += row_h + 10

        # Footer Status Bar
        fy = self.height - 26
        cv2.line(canvas, (x1, fy - 24), (x2, fy - 24), CARD_BORDER, 1)
        cv2.circle(canvas, (x1 + 8, fy - 6), 4, GREEN, -1)
        cv2.putText(canvas, f"ENGINE: {self.engine_label}", (x1 + 20, fy - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "BoT-SORT  |  ZONE ACTIVE", (x2 - 190, fy - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.40, CYAN, 1, cv2.LINE_AA)
