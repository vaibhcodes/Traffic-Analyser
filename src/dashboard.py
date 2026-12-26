"""NumberNetra Control Center Dashboard Renderer (OpenCV).

1920x1080 split-screen layout:
  - Left column (1440 px): aspect-preserving source view (1440x810 centered for 16:9)
    with purpose-built header/footer strips, cyan monitoring zone, minimal distant
    labels, short track IDs at the zone, and clamped non-overflowing badges.
  - Right sidebar (480 px): NumberNetra brand with REPLAY/LIVE pill & source clock,
    2x2 counts (LOCKED / REVIEW / NO_READ / IN ZONE), single-track spotlight with
    active ID, best safe crop, large reading/status, consensus score & distinct read
    count, 3 recent finalized events, and actual engine name footer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .detector import VehicleDetection
from .voting import TrackState

# NumberNetra palette (OpenCV BGR order)
BG_DARK = (32, 19, 11)      # Charcoal #0B1320
HEADER_BG = (42, 26, 16)    # Slightly elevated strip
CARD_BG = (48, 30, 18)      # Panel card surface
CARD_BORDER = (78, 56, 38)  # Subtle slate border
CYAN = (208, 217, 67)       # Zone #43D9D0
BLUE = (255, 155, 84)       # Active tracking #549BFF
GREEN = (153, 211, 52)      # LOCKED #34D399 (mint)
YELLOW = (86, 189, 246)     # REVIEW #F6BD56 (amber)
RED = (133, 113, 251)       # NO_READ #FB7185 (coral)
TEXT_WHITE = (242, 244, 248)
TEXT_MUTED = (165, 174, 186)
IND_BLUE = (180, 75, 15)


def compute_letterbox_transform(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> tuple[float, int, int, int, int]:
    """Compute one aspect-preserving transform `(scale, offset_x, offset_y, draw_w, draw_h)`."""
    sw = max(1, int(src_w))
    sh = max(1, int(src_h))
    scale = min(dst_w / float(sw), dst_h / float(sh))
    draw_w = max(1, round(sw * scale))
    draw_h = max(1, round(sh * scale))
    offset_x = (dst_w - draw_w) // 2
    offset_y = (dst_h - draw_h) // 2
    return scale, offset_x, offset_y, draw_w, draw_h


def map_box_to_canvas(
    box: tuple[int, int, int, int] | list[float],
    scale: float,
    offset_x: int,
    offset_y: int,
) -> tuple[int, int, int, int]:
    """Map source pixel coordinates `(x1, y1, x2, y2)` onto the dashboard canvas."""
    x1 = offset_x + round(float(box[0]) * scale)
    y1 = offset_y + round(float(box[1]) * scale)
    x2 = offset_x + round(float(box[2]) * scale)
    y2 = offset_y + round(float(box[3]) * scale)
    return x1, y1, x2, y2


@dataclass
class RecentDetectionItem:
    track_id: int
    plate_text: str
    vehicle_type: str
    timestamp_str: str
    confidence: float
    success: bool
    status: str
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


def _status_color(status: str) -> tuple[int, int, int]:
    s = str(status or "").upper()
    if s == "LOCKED":
        return GREEN
    if s == "REVIEW":
        return YELLOW
    if s == "NO_READ":
        return RED
    if s in ("READING", "TRACKING"):
        return BLUE
    return TEXT_MUTED


def _plate_colors(category: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return `(background_bgr, text_bgr)` for Indian HSRP plate categories."""
    cat = (category or "PRIVATE").upper()
    if cat == "COMMERCIAL":
        return (35, 205, 245), (18, 18, 18)
    if cat == "EV":
        return (75, 165, 45), (250, 250, 250)
    if cat == "RENTAL":
        return (28, 28, 28), (40, 210, 245)
    if cat == "TEMP":
        return (35, 205, 245), (30, 30, 210)
    if cat == "TRADE_CERT":
        return (45, 50, 210), (250, 250, 250)
    return (242, 244, 246), (18, 18, 18)


class ANPRDashboardRenderer:
    """Renders the 1920x1080 NumberNetra Control Center frame."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        sidebar_width: int = 480,
        engine_label: str = "UNCONFIGURED",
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

        # Active spotlight state — strictly bound to one track ID
        self.spot_track_id: int | None = None
        self.spot_crop: np.ndarray | None = None
        self.spot_text: str = "WAITING..."
        self.spot_formatted: str = "-- -- -- ----"
        self.spot_conf: float = 0.0
        self.spot_frame_conf: float = 0.0
        self.spot_frame_text: str = ""
        self.spot_reads: int = 0
        self.spot_evidence_count: int = 0
        self.spot_status: str = "IDLE"
        self.spot_vehicle: str = "VEHICLE"
        self.spot_category: str = "PRIVATE"
        self.spot_is_valid_indian: bool = False

    def clear_spotlight(self) -> None:
        """Clear stale spotlight crop, reading, and evidence counters."""
        self.spot_track_id = None
        self.spot_crop = None
        self.spot_text = "WAITING..."
        self.spot_formatted = "-- -- -- ----"
        self.spot_conf = 0.0
        self.spot_frame_conf = 0.0
        self.spot_frame_text = ""
        self.spot_reads = 0
        self.spot_evidence_count = 0
        self.spot_status = "IDLE"
        self.spot_vehicle = "VEHICLE"
        self.spot_category = "PRIVATE"
        self.spot_is_valid_indian = False

    def displayed_recent_items(self) -> list[RecentDetectionItem]:
        """Return at most 3 recent finalized events for sidebar display."""
        return list(self.recent)[:3]

    def record_closed_track(self, st: TrackState, elapsed_sec: float) -> None:
        ts = _format_timer(elapsed_sec)
        self.total_events += 1
        is_valid = st.status == "LOCKED" and st.format_type != "UNKNOWN" and bool(st.voted_text)
        if is_valid:
            self.plates_read_count += 1
            status_word = "LOCKED"
            disp_text = st.voted_text
            success = True
        elif st.status == "REVIEW":
            self.review_count += 1
            status_word = "REVIEW"
            disp_text = st.voted_text or "REVIEW"
            success = False
        else:
            self.no_read_count += 1
            status_word = "NO_READ"
            disp_text = "NO_READ"
            success = False

        self.recent.appendleft(
            RecentDetectionItem(
                track_id=st.track_id,
                plate_text=disp_text,
                vehicle_type=st.vehicle_type,
                timestamp_str=ts,
                confidence=float(st.voted_confidence) if status_word != "NO_READ" else 0.0,
                success=success,
                status=status_word,
                plate_category=st.plate_category,
                is_valid_indian=is_valid,
                crop=st.best_crop.copy() if st.best_crop is not None else None,
            )
        )
        # Clear spotlight immediately when its bound track closes to prevent stale flicker
        if self.spot_track_id == st.track_id:
            self.clear_spotlight()

    def update_spotlight(self, st: TrackState) -> None:
        if self.spot_track_id != st.track_id:
            # Reset previous track's artifacts before loading a new track
            self.clear_spotlight()
            self.spot_track_id = st.track_id
        if st.best_crop is not None:
            self.spot_crop = st.best_crop
        self.spot_vehicle = st.vehicle_type
        self.spot_status = st.status
        self.spot_category = st.plate_category
        self.spot_is_valid_indian = st.status == "LOCKED" and st.format_type != "UNKNOWN" and bool(st.voted_text)
        self.spot_reads = len(st.observations)
        self.spot_evidence_count = st.evidence_count if st.evidence_count > 0 else len(st.observations)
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
        fh, fw = frame.shape[:2]
        scale, ox, oy, draw_w, draw_h = compute_letterbox_transform(
            fw, fh, self.video_width, self.height
        )

        # ---- 1. Left Column: Header Strip + Aspect-Preserving Feed + Footer Strip ----
        resized = cv2.resize(frame, (draw_w, draw_h), interpolation=cv2.INTER_AREA)
        canvas[oy : oy + draw_h, ox : ox + draw_w] = resized

        # Purpose-built header & footer strips (replaces bare black letterbox margins)
        if oy > 0:
            cv2.rectangle(canvas, (0, 0), (self.video_width, oy), HEADER_BG, -1)
            cv2.line(canvas, (0, oy - 1), (self.video_width, oy - 1), CARD_BORDER, 1)
            mode_txt = "LIVE CAMERA STREAM" if is_live else "RECORDED REPLAY"
            cv2.putText(
                canvas,
                f"NUMBERNETRA  |  {mode_txt}",
                (28, max(32, oy // 2 + 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                TEXT_WHITE,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"SOURCE {fw}x{fh}  ->  {draw_w}x{draw_h} (ASPECT PRESERVED)",
                (self.video_width - 520, max(32, oy // 2 + 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )
        bottom_start = oy + draw_h
        if bottom_start < self.height:
            cv2.rectangle(canvas, (0, bottom_start), (self.video_width, self.height), HEADER_BG, -1)
            cv2.line(canvas, (0, bottom_start), (self.video_width, bottom_start), CARD_BORDER, 1)
            mid_y = bottom_start + (self.height - bottom_start) // 2 + 6
            cv2.putText(
                canvas,
                "CYAN: MONITORING ZONE   |   BLUE: TRACKING   |   MINT: LOCKED   |   AMBER: REVIEW   |   CORAL: NO_READ",
                (28, mid_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )

        # Apply the SAME coordinate transform to monitoring zone & vehicle boxes
        zx1, zy1, zx2, zy2 = map_box_to_canvas(zone_rect_px, scale, ox, oy)
        zx1 = max(ox, min(ox + draw_w - 1, zx1))
        zy1 = max(oy, min(oy + draw_h - 1, zy1))
        zx2 = max(zx1 + 1, min(ox + draw_w, zx2))
        zy2 = max(zy1 + 1, min(oy + draw_h, zy2))
        cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), CYAN, 3)

        occupied_labels: list[tuple[int, int, int, int]] = []
        for v in vehicles:
            if not draw_all_vehicles and not v.in_zone:
                continue
            x1, y1, x2, y2 = map_box_to_canvas(v.bbox, scale, ox, oy)
            x1 = max(ox, min(ox + draw_w - 1, x1))
            y1 = max(oy, min(oy + draw_h - 1, y1))
            x2 = max(x1 + 1, min(ox + draw_w, x2))
            y2 = max(y1 + 1, min(oy + draw_h, y2))

            st = tracks.get(v.track_id)
            if not v.in_zone:
                # Minimal clutter on distant/out-of-zone vehicles
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (120, 110, 90), 1)
                continue

            status_c = _status_color(st.status) if st is not None else BLUE
            cv2.rectangle(canvas, (x1, y1), (x2, y2), status_c, 2)

            # Short track ID tag at the monitoring zone
            id_lbl = f"#{v.track_id}" if (show_track_id or v.in_zone) else v.label
            (tw, th), _ = cv2.getTextSize(id_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            lx1 = max(ox, min(ox + draw_w - tw - 12, x1))
            ly1 = max(oy, y1 - th - 10)
            # Nudge down gently if overlapping a prior label
            for ox1, oy1, ox2, oy2 in occupied_labels:
                if not (lx1 + tw + 12 < ox1 or lx1 > ox2 or ly1 + th + 10 < oy1 or ly1 > oy2):
                    ly1 = min(oy + draw_h - th - 12, oy2 + 4)
            cv2.rectangle(canvas, (lx1, ly1), (lx1 + tw + 12, ly1 + th + 10), status_c, -1)
            cv2.putText(
                canvas,
                id_lbl,
                (lx1 + 6, ly1 + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                BG_DARK,
                2,
                cv2.LINE_AA,
            )
            occupied_labels.append((lx1, ly1, lx1 + tw + 12, ly1 + th + 10))

            if st is not None and st.voted_text:
                b_txt = st.voted_text if st.status == "LOCKED" else f"{st.voted_text} ({st.status})"
                (bw, bh), _ = cv2.getTextSize(b_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
                bx = max(ox + 8, min(ox + draw_w - bw - 16, x1 + max(0, (x2 - x1 - bw) // 2)))
                by = max(oy + bh + 12, min(oy + draw_h - 14, y2 - 18))
                cv2.rectangle(canvas, (bx - 8, by - bh - 8), (bx + bw + 8, by + 8), status_c, -1)
                cv2.putText(
                    canvas,
                    b_txt,
                    (bx, by),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    BG_DARK,
                    2,
                    cv2.LINE_AA,
                )

        # ---- 2. Right Sidebar Control Center (480 px) ----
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

        # 1. Header: NumberNetra + REPLAY / LIVE pill + source clock
        _draw_rounded_rect(canvas, (x1, 22), (x1 + 46, 68), BLUE, -1, radius=10)
        cv2.putText(canvas, "NN", (x1 + 7, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.72, BG_DARK, 2, cv2.LINE_AA)
        cv2.putText(canvas, "NumberNetra", (x1 + 58, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.80, TEXT_WHITE, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Indian ANPR Monitor", (x1 + 58, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

        pill_txt = "LIVE" if is_live else "REPLAY"
        pill_bg = (52, 42, 82) if is_live else (58, 40, 26)
        pill_fg = RED if is_live else CYAN
        _draw_rounded_rect(canvas, (x2 - 96, 20), (x2, 46), pill_bg, -1, radius=12)
        cv2.circle(canvas, (x2 - 80, 33), 4, pill_fg, -1)
        cv2.putText(canvas, pill_txt, (x2 - 68, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.44, pill_fg, 2, cv2.LINE_AA)
        cv2.putText(canvas, _format_timer(elapsed_sec), (x2 - 66, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT_WHITE, 2, cv2.LINE_AA)

        # 2. Four counts in TWO rows (2x2) — clearly separating cumulative vs live IN ZONE
        gap = 12
        kw = (cw - gap) // 2
        kh = 78
        k_rows = [
            [
                ("LOCKED", "TOTAL", str(self.plates_read_count), GREEN),
                ("REVIEW", "TOTAL", str(self.review_count), YELLOW),
            ],
            [
                ("NO_READ", "TOTAL", str(self.no_read_count), RED),
                ("IN ZONE", "NOW", str(in_zone_count), BLUE),
            ],
        ]
        for r_idx, row in enumerate(k_rows):
            ky1 = 92 + r_idx * (kh + 10)
            ky2 = ky1 + kh
            for c_idx, (label, scope, value, color) in enumerate(row):
                kx1 = x1 + c_idx * (kw + gap)
                kx2 = kx1 + kw
                _draw_rounded_rect(canvas, (kx1, ky1), (kx2, ky2), CARD_BG, -1, radius=10)
                _draw_rounded_rect(canvas, (kx1, ky1), (kx2, ky2), CARD_BORDER, 1, radius=10)
                cv2.putText(canvas, label, (kx1 + 12, ky1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
                cv2.putText(canvas, scope, (kx2 - 58, ky1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.34, TEXT_MUTED, 1, cv2.LINE_AA)
                cv2.line(canvas, (kx1 + 12, ky1 + 38), (kx1 + 12, ky2 - 12), color, 3)
                cv2.putText(canvas, value, (kx1 + 24, ky2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.05, TEXT_WHITE, 2, cv2.LINE_AA)

        # 3. Active track ID & best safe crop
        py1, py2 = 282, 508
        _draw_rounded_rect(canvas, (x1, py1), (x2, py2), CARD_BG, -1, radius=12)
        _draw_rounded_rect(canvas, (x1, py1), (x2, py2), CARD_BORDER, 1, radius=12)
        track_lbl = f"ACTIVE TRACK #{self.spot_track_id}" if self.spot_track_id is not None else "ACTIVE TRACK: IDLE"
        cv2.putText(canvas, track_lbl, (x1 + 14, py1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_MUTED, 1, cv2.LINE_AA)
        st_color = _status_color(self.spot_status)
        _draw_rounded_rect(canvas, (x2 - 112, py1 + 10), (x2 - 12, py1 + 36), (40, 28, 20), -1, radius=10)
        cv2.putText(canvas, self.spot_status[:8], (x2 - 100, py1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.40, st_color, 1, cv2.LINE_AA)

        cx1, cy1, cx2, cy2 = x1 + 28, py1 + 48, x2 - 28, py2 - 20
        cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), BG_DARK, -1)
        if self.spot_crop is not None and self.spot_crop.size > 0:
            ch, cw_img = self.spot_crop.shape[:2]
            sc = min((cx2 - cx1 - 8) / float(cw_img), (cy2 - cy1 - 8) / float(ch))
            tw, th = max(1, int(cw_img * sc)), max(1, int(ch * sc))
            crop_r = cv2.resize(self.spot_crop, (tw, th), interpolation=cv2.INTER_CUBIC)
            ox_c = cx1 + (cx2 - cx1 - tw) // 2
            oy_c = cy1 + (cy2 - cy1 - th) // 2
            canvas[oy_c : oy_c + th, ox_c : ox_c + tw] = crop_r
        else:
            cv2.putText(canvas, "NO ACTIVE CROP", (cx1 + 108, (cy1 + cy2) // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.54, TEXT_MUTED, 1, cv2.LINE_AA)

        # Cyan corner brackets on spotlight
        bl = 16
        for (px, py, dx, dy) in [
            (cx1 - 6, cy1 - 6, 1, 1),
            (cx2 + 6, cy1 - 6, -1, 1),
            (cx1 - 6, cy2 + 6, 1, -1),
            (cx2 + 6, cy2 + 6, -1, -1),
        ]:
            cv2.line(canvas, (px, py), (px + dx * bl, py), CYAN, 2)
            cv2.line(canvas, (px, py), (px, py + dy * bl), CYAN, 2)

        # 4. Large masked reading or status + 5. Consensus score & distinct read count
        ry1, ry2 = 524, 682
        _draw_rounded_rect(canvas, (x1, ry1), (x2, ry2), CARD_BG, -1, radius=12)
        _draw_rounded_rect(canvas, (x1, ry1), (x2, ry2), CARD_BORDER, 1, radius=12)
        cv2.putText(canvas, "READING / STATUS", (x1 + 14, ry1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)

        px1, py_p1, px2, py_p2 = x1 + 16, ry1 + 40, x2 - 16, ry1 + 106
        if self.spot_is_valid_indian:
            plate_bg, plate_fg = _plate_colors(self.spot_category)
            _draw_rounded_rect(canvas, (px1, py_p1), (px2, py_p2), plate_bg, -1, radius=8)
            _draw_rounded_rect(canvas, (px1, py_p1), (px2, py_p2), GREEN, 2, radius=8)
            _draw_rounded_rect(canvas, (px1 + 2, py_p1 + 2), (px1 + 42, py_p2 - 2), IND_BLUE, -1, radius=6)
            cv2.putText(canvas, "IND", (px1 + 8, py_p2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
            disp_plate = self.spot_formatted
            text_offset = 46
        else:
            _draw_rounded_rect(canvas, (px1, py_p1), (px2, py_p2), BG_DARK, -1, radius=8)
            _draw_rounded_rect(canvas, (px1, py_p1), (px2, py_p2), st_color, 2, radius=8)
            plate_fg = st_color if self.spot_status != "IDLE" else TEXT_MUTED
            disp_plate = self.spot_text if self.spot_status != "IDLE" else "-- -- -- ----"
            text_offset = 8

        font_scale = 0.96 if len(disp_plate) <= 13 else 0.78
        (pw, ph), _ = cv2.getTextSize(disp_plate, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ptx = px1 + text_offset + max(4, (px2 - px1 - text_offset - 4 - pw) // 2)
        pty = py_p1 + (py_p2 - py_p1 + ph) // 2 - 2
        cv2.putText(canvas, disp_plate, (ptx, pty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, plate_fg, 2, cv2.LINE_AA)

        # Consensus bar + distinct read count
        cv2.putText(canvas, "CONSENSUS", (x1 + 16, ry2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_MUTED, 1, cv2.LINE_AA)
        segs = 14
        filled = round(max(0.0, min(1.0, self.spot_conf)) * segs)
        bar_x = x1 + 104
        for i in range(segs):
            seg_c = st_color if i < filled else BG_DARK
            cv2.rectangle(canvas, (bar_x + i * 10, ry2 - 30), (bar_x + i * 10 + 7, ry2 - 18), seg_c, -1)
        meta_txt = f"{int(self.spot_conf * 100)}% | {self.spot_evidence_count} distinct"
        cv2.putText(canvas, meta_txt, (bar_x + segs * 10 + 10, ry2 - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_WHITE, 1, cv2.LINE_AA)

        # 6. Three recent finalized events with timestamps
        dy = 710
        cv2.putText(canvas, "RECENT FINALIZED (LAST 3)", (x1 + 4, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{self.total_events} total", (x2 - 68, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)

        row_y = dy + 16
        row_h = 74
        for item in self.displayed_recent_items():
            _draw_rounded_rect(canvas, (x1, row_y), (x2, row_y + row_h), CARD_BG, -1, radius=10)
            _draw_rounded_rect(canvas, (x1, row_y), (x2, row_y + row_h), CARD_BORDER, 1, radius=10)
            tx1, ty1, tx2, ty2 = x1 + 10, row_y + 10, x1 + 98, row_y + row_h - 10
            cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), BG_DARK, -1)
            if item.crop is not None and item.crop.size > 0:
                th_crop = cv2.resize(item.crop, (tx2 - tx1, ty2 - ty1), interpolation=cv2.INTER_AREA)
                canvas[ty1:ty2, tx1:tx2] = th_crop
            ic = _status_color(item.status)
            cv2.putText(canvas, item.plate_text[:14], (tx2 + 12, row_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, TEXT_WHITE, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"#{item.track_id} {item.vehicle_type} | {item.timestamp_str}", (tx2 + 12, row_y + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
            _draw_rounded_rect(canvas, (x2 - 96, row_y + 22), (x2 - 12, row_y + 50), BG_DARK, -1, radius=10)
            cv2.putText(canvas, item.status[:7], (x2 - 86, row_y + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.40, ic, 1, cv2.LINE_AA)
            row_y += row_h + 12

        # 7. Footer: actual engine name
        fy = self.height - 26
        cv2.line(canvas, (x1, fy - 24), (x2, fy - 24), CARD_BORDER, 1)
        cv2.circle(canvas, (x1 + 8, fy - 6), 4, CYAN, -1)
        cv2.putText(canvas, f"ENGINE: {self.engine_label}", (x1 + 20, fy - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "NumberNetra", (x2 - 102, fy - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, BLUE, 1, cv2.LINE_AA)
