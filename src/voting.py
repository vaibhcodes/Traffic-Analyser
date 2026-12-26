"""Confidence-weighted multi-frame voting & per-vehicle track state machine.

Features:
  - Quality gate (min plate width, sharpness, detector confidence) and minimum frame gap
    before counting a read toward locking.
  - Edit-distance alignment before character-position consensus voting for reads of varying lengths.
  - Invalid Indian plate text NEVER becomes LOCKED; it is assigned status REVIEW.
  - Keeps collecting after an early lock if a clearly better crop arrives, and decides the
    final value when the track closes.
  - Removes closed tracks from memory to prevent unbounded growth on long streams.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .indian_plates import validate_and_correct_indian_plate
from .preprocess import classify_indian_plate_color, estimate_sharpness


def _align_to_reference(seq: str, ref: str) -> list[str]:
    """Align `seq` onto `ref`'s character positions via Levenshtein/Needleman-Wunsch DP.

    Returns a list of length `len(ref)`, with `""` representing a deletion (gap).
    """
    n, m = len(ref), len(seq)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == seq[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)

    aligned: list[str] = [""] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == seq[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                aligned[i - 1] = seq[j - 1]
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned[i - 1] = ""  # gap in seq
            i -= 1
        else:
            j -= 1  # extra char in seq skipped relative to ref
    return aligned


@dataclass
class PlateObservation:
    frame_idx: int
    raw_text: str
    normalized_text: str
    formatted_text: str
    confidence: float
    is_valid_indian: bool
    format_type: str
    sharpness: float
    plate_width: int = 0
    detector_conf: float = 1.0
    crop_score: float = 0.0
    edits_made: int = 0
    crop: np.ndarray | None = None


@dataclass
class TrackState:
    track_id: int
    vehicle_type: str
    first_seen_frame: int
    last_seen_frame: int
    in_zone: bool = False
    ever_in_zone: bool = False
    status: str = "TRACKING"  # TRACKING | READING | LOCKED | REVIEW | NO_READ
    observations: list[PlateObservation] = field(default_factory=list)
    last_counted_frame: int | None = None
    best_crop: np.ndarray | None = None
    best_crop_score: float = -1.0
    best_frame_text: str = ""
    best_frame_conf: float = 0.0
    voted_text: str = ""
    voted_formatted: str = ""
    voted_confidence: float = 0.0  # Heuristic consensus score (NOT measured accuracy)
    plate_category: str = "PRIVATE"
    format_type: str = "UNKNOWN"
    decision_reason: str = "no_observations"
    evidence_count: int = 0
    logged: bool = False
    locked_frame: int | None = None


def decide_track_status(
    *,
    evidence_count: int,
    is_valid_format: bool,
    agreement: float,
    consensus_score: float,
    min_reads_to_lock: int,
    lock_confidence: float,
    min_agreement: float,
    closing: bool,
) -> tuple[str, str]:
    """Single shared status decision for live updates, stale close, EOF & shutdown.

    Closing a track NEVER relaxes thresholds. Returns (status, decision_reason).
    """
    if evidence_count <= 0:
        return ("NO_READ", "no_observations") if closing else ("READING", "no_observations")
    if not is_valid_format:
        return ("REVIEW" if closing or evidence_count >= min_reads_to_lock else "READING"), "invalid_format"
    if evidence_count < min_reads_to_lock:
        return ("REVIEW" if closing else "READING"), "insufficient_reads"
    if agreement < min_agreement:
        return "REVIEW", "low_agreement"
    if consensus_score < lock_confidence:
        return "REVIEW", "low_consensus_score"
    return "LOCKED", "consensus_locked"


class MultiFrameVoter:
    """Maintains per-track OCR observations and produces locked Indian plate readings."""

    def __init__(
        self,
        min_reads_to_lock: int = 3,
        lock_confidence: float = 0.85,
        min_agreement: float = 0.65,
        min_ocr_confidence: float = 0.35,
        valid_format_bonus: float = 0.15,
        missing_frames_to_close: int = 18,
        max_history_per_track: int = 25,
        min_plate_width: int = 48,
        min_sharpness: float = 0.0,
        min_detector_conf: float = 0.0,
        min_frame_gap: int = 0,
        better_crop_margin: float = 0.08,
        require_four_digits: bool = True,
        max_edits: int = 2,
    ) -> None:
        self.min_reads_to_lock = min_reads_to_lock
        self.lock_confidence = lock_confidence
        self.min_agreement = min_agreement
        self.min_ocr_confidence = min_ocr_confidence
        self.valid_format_bonus = valid_format_bonus
        self.missing_frames_to_close = missing_frames_to_close
        self.max_history_per_track = max_history_per_track
        self.min_plate_width = min_plate_width
        self.min_sharpness = min_sharpness
        self.min_detector_conf = min_detector_conf
        self.min_frame_gap = min_frame_gap
        self.better_crop_margin = better_crop_margin
        self.require_four_digits = require_four_digits
        self.max_edits = max_edits
        self.tracks: dict[int, TrackState] = {}

    def touch_track(
        self,
        track_id: int,
        vehicle_type: str,
        frame_idx: int,
        in_zone: bool,
    ) -> TrackState:
        st = self.tracks.get(track_id)
        if st is None:
            st = TrackState(
                track_id=track_id,
                vehicle_type=vehicle_type,
                first_seen_frame=frame_idx,
                last_seen_frame=frame_idx,
                in_zone=in_zone,
                ever_in_zone=in_zone,
                status="READING" if in_zone else "TRACKING",
            )
            self.tracks[track_id] = st
        else:
            st.last_seen_frame = frame_idx
            st.vehicle_type = vehicle_type or st.vehicle_type
            st.in_zone = in_zone
            if in_zone:
                st.ever_in_zone = True
                if st.status == "TRACKING":
                    st.status = "READING"
        return st

    def add_observation(
        self,
        track_id: int,
        vehicle_type: str,
        frame_idx: int,
        raw_text: str,
        confidence: float,
        crop: np.ndarray | None = None,
        detector_conf: float = 1.0,
    ) -> TrackState:
        st = self.touch_track(track_id, vehicle_type, frame_idx, in_zone=True)
        val = validate_and_correct_indian_plate(
            raw_text,
            require_four_digits=self.require_four_digits,
            max_edits=self.max_edits,
        )

        sharpness = estimate_sharpness(crop) if crop is not None else 0.0
        plate_width = int(crop.shape[1]) if (crop is not None and crop.size > 0) else 0
        crop_score = (float(confidence) * 0.7) + (min(sharpness, 400.0) / 400.0) * 0.3
        is_better_crop = crop_score > (st.best_crop_score + self.better_crop_margin)

        # Track the sharpest readable crop for display
        if crop is not None and crop.size > 0 and crop_score > st.best_crop_score:
            st.best_crop_score = crop_score
            st.best_crop = crop.copy()
            st.plate_category = classify_indian_plate_color(crop)
            if val.normalized:
                st.best_frame_text = val.normalized
                st.best_frame_conf = float(confidence)

        if not val.normalized or confidence < self.min_ocr_confidence:
            return st

        # Quality gate (applies when crop/detector metadata is provided or thresholds > 0)
        if plate_width < self.min_plate_width:
            return st
        if sharpness < self.min_sharpness:
            return st
        if detector_conf < self.min_detector_conf:
            return st

        # After an early lock, keep collecting ONLY if a clearly better crop arrives
        if st.status == "LOCKED" and not is_better_crop:
            return st

        # Repeated frames NEVER count as independent support
        if st.last_counted_frame is not None and frame_idx == st.last_counted_frame:
            return st

        # Minimum frame spacing gate between counted reads (bypassed ONLY for a strictly newer, clearly better post-lock crop)
        if (
            st.last_counted_frame is not None
            and (frame_idx - st.last_counted_frame) < self.min_frame_gap
            and not (st.status == "LOCKED" and is_better_crop)
        ):
            return st

        effective_conf = max(0.05, min(1.0, float(confidence) - val.correction_penalty))
        obs = PlateObservation(
            frame_idx=frame_idx,
            raw_text=raw_text,
            normalized_text=val.normalized,
            formatted_text=val.formatted,
            confidence=effective_conf,
            is_valid_indian=val.is_valid,
            format_type=val.format_type,
            sharpness=sharpness,
            plate_width=plate_width,
            detector_conf=float(detector_conf),
            crop_score=crop_score,
            edits_made=val.edits_made,
            crop=None,
        )
        st.observations.append(obs)
        st.last_counted_frame = frame_idx
        if len(st.observations) > self.max_history_per_track:
            st.observations.pop(0)

        self._recompute_vote(st, frame_idx)
        return st

    def _recompute_vote(self, st: TrackState, frame_idx: int, *, closing: bool = False) -> None:
        if not st.observations:
            return

        # 1. Whole-plate weighted vote
        scores: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for obs in st.observations:
            bonus = self.valid_format_bonus if obs.is_valid_indian else 0.0
            scores[obs.normalized_text] += obs.confidence + bonus
            counts[obs.normalized_text] += 1

        winner, win_score = max(scores.items(), key=lambda kv: kv[1])
        total_score = sum(scores.values())
        avg_conf = win_score / max(counts[winner], 1)

        # 2. Edit-distance aligned character-position consensus voting across ALL reads
        used_consensus = False
        char_agreement = 0.0
        if len(st.observations) >= 3:
            # Choose the highest-score observation text as the alignment reference
            ref = winner
            pos_agreements: list[float] = []
            consensus_chars: list[str] = []
            aligned_rows = [(_align_to_reference(o.normalized_text, ref), o.confidence) for o in st.observations]
            for pos in range(len(ref)):
                ch_weights: dict[str, float] = defaultdict(float)
                pos_total = 0.0
                for aligned, w in aligned_rows:
                    ch = aligned[pos]
                    if ch:
                        ch_weights[ch] += w
                        pos_total += w
                if ch_weights:
                    best_ch, best_ch_w = max(ch_weights.items(), key=lambda kv: kv[1])
                    consensus_chars.append(best_ch)
                    pos_agreements.append(best_ch_w / max(pos_total, 1e-6))
            consensus_str = "".join(consensus_chars)
            cons_val = validate_and_correct_indian_plate(
                consensus_str,
                require_four_digits=self.require_four_digits,
                max_edits=self.max_edits,
            )
            if cons_val.is_valid:
                winner = cons_val.normalized
                used_consensus = True
            char_agreement = sum(pos_agreements) / max(len(pos_agreements), 1)

        final_val = validate_and_correct_indian_plate(
            winner,
            require_four_digits=self.require_four_digits,
            max_edits=self.max_edits,
        )
        agreement = max(win_score / max(total_score, 1e-6), char_agreement if used_consensus else 0.0)
        mean_obs_conf = (
            sum(o.confidence for o in st.observations) / max(len(st.observations), 1)
            if used_consensus
            else avg_conf
        )
        combined_conf = min(0.99, max(0.0, 0.55 * min(mean_obs_conf, 1.0) + 0.45 * agreement))

        st.voted_text = final_val.normalized
        st.voted_formatted = final_val.formatted
        st.voted_confidence = combined_conf
        st.format_type = final_val.format_type
        st.evidence_count = len(st.observations)

        # Single shared decision function — NO threshold relaxation on close & NO extra-read bypass
        new_status, reason = decide_track_status(
            evidence_count=st.evidence_count,
            is_valid_format=final_val.is_valid,
            agreement=agreement,
            consensus_score=combined_conf,
            min_reads_to_lock=self.min_reads_to_lock,
            lock_confidence=self.lock_confidence,
            min_agreement=self.min_agreement,
            closing=closing,
        )
        st.status = new_status
        st.decision_reason = reason
        if new_status == "LOCKED":
            st.locked_frame = st.locked_frame or frame_idx
        elif st.locked_frame is not None and new_status != "LOCKED":
            # Demoted after stronger conflicting evidence — clear stale lock frame
            st.locked_frame = None

    def _close_track(self, st: TrackState, frame_idx: int) -> None:
        if st.observations:
            self._recompute_vote(st, frame_idx, closing=True)
        else:
            status, reason = decide_track_status(
                evidence_count=0,
                is_valid_format=False,
                agreement=0.0,
                consensus_score=0.0,
                min_reads_to_lock=self.min_reads_to_lock,
                lock_confidence=self.lock_confidence,
                min_agreement=self.min_agreement,
                closing=True,
            )
            st.status = status
            st.decision_reason = reason
            st.evidence_count = 0
        st.logged = True

    def finalize_stale_tracks(self, frame_idx: int) -> list[TrackState]:
        """Finalize stale tracks via the shared decision function and remove from memory."""
        closed: list[TrackState] = []
        to_remove: list[int] = []

        for tid, st in self.tracks.items():
            if st.logged:
                to_remove.append(tid)
                continue
            age = frame_idx - st.last_seen_frame
            if age < self.missing_frames_to_close:
                continue

            to_remove.append(tid)
            if not st.ever_in_zone:
                continue

            self._close_track(st, frame_idx)
            closed.append(st)

        for tid in to_remove:
            self.tracks.pop(tid, None)

        return closed

    def finalize_all_tracks(self, frame_idx: int) -> list[TrackState]:
        """Finalize all remaining in-zone tracks (EOF / controlled shutdown) via shared rules."""
        closed: list[TrackState] = []
        for st in list(self.tracks.values()):
            if not st.logged and st.ever_in_zone:
                self._close_track(st, frame_idx)
                closed.append(st)
        self.tracks.clear()
        return closed

    def active_in_zone_count(self, frame_idx: int, active_window: int = 3) -> int:
        return sum(
            1
            for st in self.tracks.values()
            if st.in_zone and (frame_idx - st.last_seen_frame) <= active_window
        )
