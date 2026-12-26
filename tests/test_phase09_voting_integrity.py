"""TDD regression tests for Phase 09: stop weak reads from becoming LOCKED."""

from __future__ import annotations

import numpy as np

from src.voting import MultiFrameVoter


def _sharp_crop(h: int = 40, w: int = 120) -> np.ndarray:
    crop = np.full((h, w, 3), 240, dtype=np.uint8)
    crop[8 : h - 8, 10 : w - 10 : 6] = 20
    return crop


def test_one_valid_observation_at_eof_stays_review() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.85, min_plate_width=0, min_sharpness=0.0)
    voter.add_observation(1, "CAR", 1, "MH12DE1433", 0.96)
    closed = voter.finalize_all_tracks(frame_idx=5)
    assert len(closed) == 1
    assert closed[0].status == "REVIEW"
    assert closed[0].decision_reason == "insufficient_reads"
    assert closed[0].evidence_count == 1


def test_two_valid_observations_below_min_stay_review() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.85, min_plate_width=0, min_sharpness=0.0)
    voter.add_observation(1, "CAR", 1, "MH12DE1433", 0.96)
    voter.add_observation(1, "CAR", 5, "MH12DE1433", 0.95)
    closed = voter.finalize_stale_tracks(frame_idx=50)
    assert len(closed) == 1
    assert closed[0].status == "REVIEW"
    assert closed[0].decision_reason == "insufficient_reads"
    assert closed[0].evidence_count == 2


def test_many_low_score_valid_reads_never_bypass_threshold() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.85, min_plate_width=0, min_sharpness=0.0)
    for f_idx in (1, 5, 9, 13, 17, 21):
        st = voter.add_observation(2, "CAR", f_idx, "MH12DE1433", 0.45)
    assert st.status != "LOCKED"
    closed = voter.finalize_all_tracks(frame_idx=30)
    assert closed[0].status == "REVIEW"
    assert closed[0].decision_reason == "low_consensus_score"
    assert closed[0].evidence_count == 6


def test_malformed_text_and_empty_track() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.85, min_plate_width=0, min_sharpness=0.0)
    voter.touch_track(10, "CAR", 1, in_zone=True)  # empty track
    for f_idx in (1, 4, 7):
        voter.add_observation(11, "CAR", f_idx, "ZZ99XX1", 0.95)
    closed = {st.track_id: st for st in voter.finalize_all_tracks(frame_idx=20)}
    assert closed[10].status == "NO_READ"
    assert closed[10].decision_reason == "no_observations"
    assert closed[11].status == "REVIEW"
    assert closed[11].decision_reason == "invalid_format"


def test_close_competing_candidates_stay_review() -> None:
    voter = MultiFrameVoter(
        min_reads_to_lock=3,
        lock_confidence=0.70,
        min_agreement=0.70,
        min_plate_width=0,
        min_sharpness=0.0,
    )
    voter.add_observation(3, "CAR", 1, "MH12DE1433", 0.90)
    voter.add_observation(3, "CAR", 4, "KA03MG2345", 0.90)
    voter.add_observation(3, "CAR", 7, "MH12DE1433", 0.90)
    st = voter.add_observation(3, "CAR", 10, "KA03MG2345", 0.90)
    assert st.status == "REVIEW"
    assert st.decision_reason == "low_agreement"


def test_repeated_same_frame_not_counted_as_independent_support() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.80, min_frame_gap=1, min_plate_width=0, min_sharpness=0.0)
    voter.add_observation(4, "CAR", 10, "MH12DE1433", 0.95)
    voter.add_observation(4, "CAR", 10, "MH12DE1433", 0.95)  # repeated same frame
    voter.add_observation(4, "CAR", 10, "MH12DE1433", 0.95)  # repeated same frame
    closed = voter.finalize_all_tracks(frame_idx=20)
    assert closed[0].evidence_count == 1
    assert closed[0].status == "REVIEW"


def test_early_lock_demoted_by_stronger_conflicting_late_crop() -> None:
    voter = MultiFrameVoter(
        min_reads_to_lock=3,
        lock_confidence=0.80,
        min_agreement=0.75,
        min_plate_width=0,
        min_sharpness=0.0,
        better_crop_margin=0.02,
    )
    blurry = np.full((40, 120, 3), 200, dtype=np.uint8)
    sharp = _sharp_crop(50, 160)
    voter.add_observation(5, "CAR", 1, "MH12DE1438", 0.85, crop=blurry)
    voter.add_observation(5, "CAR", 4, "MH12DE1438", 0.85, crop=blurry)
    st = voter.add_observation(5, "CAR", 7, "MH12DE1438", 0.85, crop=blurry)
    assert st.status == "LOCKED"

    # Stronger conflicting crop arrives -> must NOT stay blindly LOCKED on stale plate!
    st = voter.add_observation(5, "CAR", 10, "KA03MG2345", 0.99, crop=sharp)
    assert st.status == "REVIEW"
    assert st.decision_reason == "low_agreement"


def test_high_quality_spaced_consensus_locks() -> None:
    voter = MultiFrameVoter(min_reads_to_lock=3, lock_confidence=0.85, min_frame_gap=2, min_plate_width=0, min_sharpness=0.0)
    voter.add_observation(6, "CAR", 1, "MH12DE1433", 0.94)
    voter.add_observation(6, "CAR", 4, "MH12DE1433", 0.95)
    st = voter.add_observation(6, "CAR", 7, "MH12DE1433", 0.96)
    assert st.status == "LOCKED"
    assert st.decision_reason == "consensus_locked"
    assert st.evidence_count == 3
    assert st.voted_text == "MH12DE1433"
