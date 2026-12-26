"""TDD tests for Phase 13: NumberNetra dashboard transform, palette, coherence & edge cases."""

from __future__ import annotations

import cv2
import numpy as np

from src.dashboard import ANPRDashboardRenderer
from src.detector import VehicleDetection
from src.voting import MultiFrameVoter


def test_single_aspect_preserving_transform_for_16x9_source() -> None:
    from src.dashboard import compute_letterbox_transform, map_box_to_canvas

    scale, ox, oy, draw_w, draw_h = compute_letterbox_transform(1920, 1080, 1440, 1080)
    assert draw_w == 1440
    assert draw_h == 810
    assert ox == 0
    assert oy == 135
    assert scale == 0.75

    # Full-frame box maps exactly to (0, 135, 1440, 945) — never stretched
    assert map_box_to_canvas((0, 0, 1920, 1080), scale, ox, oy) == (0, 135, 1440, 945)
    # Interior box maps proportionally
    assert map_box_to_canvas((200, 400, 600, 800), scale, ox, oy) == (150, 435, 450, 735)


def test_palette_constants_match_numbernetra_spec() -> None:
    from src import dashboard as d

    # OpenCV stores BGR: #0B1320, #43D9D0, #549BFF, #34D399, #F6BD56, #FB7185
    assert d.BG_DARK == (32, 19, 11)
    assert d.CYAN == (208, 217, 67)
    assert d.BLUE == (255, 155, 84)
    assert d.GREEN == (153, 211, 52)
    assert d.YELLOW == (86, 189, 246)
    assert d.RED == (133, 113, 251)


def test_spotlight_tracks_single_id_and_clears_stale_state_on_close() -> None:
    dash = ANPRDashboardRenderer(engine_label="PP-OCRv5_mobile_rec")
    voter = MultiFrameVoter(min_reads_to_lock=2, min_plate_width=0, min_sharpness=0.0, min_frame_gap=0)
    crop = np.full((32, 96, 3), 180, dtype=np.uint8)
    st1 = voter.add_observation(12, "CAR", 1, "DL3CAB1234", 0.96, crop=crop)
    st1 = voter.add_observation(12, "CAR", 2, "DL3CAB1234", 0.96, crop=crop)

    dash.update_spotlight(st1)
    assert dash.spot_track_id == 12
    assert dash.spot_evidence_count == 2
    assert dash.spot_text == "DL3CAB1234"

    # Closing the spotlighted track MUST clear stale spotlight data (no lingering old crop/plate)
    dash.record_closed_track(st1, 3.0)
    assert dash.spot_track_id is None
    assert dash.spot_crop is None
    assert dash.spot_text == "WAITING..."
    assert dash.spot_evidence_count == 0


def test_render_1080p_and_640px_edge_cases_and_recent_limit() -> None:
    dash = ANPRDashboardRenderer(engine_label="PP-OCRv5_mobile_rec")
    voter = MultiFrameVoter(min_reads_to_lock=1, min_plate_width=0, min_sharpness=0.0, min_frame_gap=0)

    # Record 5 finalized events; sidebar displays at most 3 recent finalized rows
    for i in range(5):
        st = voter.add_observation(i + 1, "AUTO", i + 1, "DL3CAB1234", 0.95)
        dash.record_closed_track(st, float(i + 1))
    assert dash.total_events == 5
    assert len(dash.displayed_recent_items()) == 3

    # Active overlapping vehicles, distant vehicle outside zone, glare & night frames
    vehs = [
        VehicleDetection(track_id=10, bbox=(50, 100, 180, 220), cls_id=2, label="CAR", conf=0.8, in_zone=False),
        VehicleDetection(track_id=11, bbox=(400, 720, 820, 1050), cls_id=2, label="CAR", conf=0.92, in_zone=True),
        VehicleDetection(track_id=12, bbox=(460, 740, 880, 1060), cls_id=3, label="AUTO", conf=0.89, in_zone=True),
    ]
    st11 = voter.add_observation(11, "CAR", 10, "22BH1234AA", 0.96)
    dash.update_spotlight(st11)

    for intensity in (15, 128, 250):  # night, mid, glare
        src = np.full((1080, 1920, 3), intensity, dtype=np.uint8)
        out = dash.render(src, vehs, voter.tracks, (20, 720, 1900, 1050), 2, 12.5, is_live=False)
        assert out.shape == (1080, 1920, 3)
        small = cv2.resize(out, (640, 360), interpolation=cv2.INTER_AREA)
        assert small.shape == (360, 640, 3)

    # Empty scene (0 vehicles) + LIVE mode
    empty_out = dash.render(
        np.zeros((1080, 1920, 3), dtype=np.uint8),
        [],
        {},
        (20, 720, 1900, 1050),
        0,
        0.0,
        is_live=True,
    )
    assert empty_out.shape == (1080, 1920, 3)
    # Header/footer strips populated (not bare black on top/bottom of 1440x810 area)
    assert int(empty_out[60, 720].sum()) > int(np.array([0, 0, 0]).sum())
