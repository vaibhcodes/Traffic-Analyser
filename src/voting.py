"""Confidence-weighted multi-frame voting & per-vehicle track state machine.

Combines multiple noisy CCTV frame reads of the same BoT-SORT track ID using:
  1. Candidate-level confidence-weighted voting (with Indian format bonus)
  2. Character-position consensus voting for reads sharing the dominant plate length
  3. Sharpness-aware best crop selection for the Control Center zoom panel
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .indian_plates import validate_and_correct_indian_plate
from .preprocess import classify_indian_plate_color, estimate_sharpness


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
    crop: np.ndarray | None = None


@dataclass
class TrackState:
    track_id: int
    vehicle_type: str
    first_seen_frame: int
    last_seen_frame: int
    in_zone: bool = False
    ever_in_zone: bool = False
    status: str = "TRACKING"  # TRACKING | READING | LOCKED | NO_READ
    observations: list[PlateObservation] = field(default_factory=list)
    best_crop: np.ndarray | None = None
    best_crop_score: float = -1.0
    best_frame_text: str = ""
    best_frame_conf: float = 0.0
    voted_text: str = ""
    voted_formatted: str = ""
    voted_confidence: float = 0.0
    plate_category: str = "PRIVATE"
    format_type: str = "UNKNOWN"
    logged: bool = False
    locked_frame: int | None = None


class MultiFrameVoter:
    """Maintains per-track OCR observations and produces locked Indian plate readings."""

    def __init__(
        self,
        min_reads_to_lock: int = 3,
        lock_confidence: float = 0.85,
        min_ocr_confidence: float = 0.35,
        valid_format_bonus: float = 0.15,
        missing_frames_to_close: int = 18,
        max_history_per_track: int = 25,
    ) -> None:
        self.min_reads_to_lock = min_reads_to_lock
        self.lock_confidence = lock_confidence
        self.min_ocr_confidence = min_ocr_confidence
        self.valid_format_bonus = valid_format_bonus
        self.missing_frames_to_close = missing_frames_to_close
        self.max_history_per_track = max_history_per_track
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
    ) -> TrackState:
        st = self.touch_track(track_id, vehicle_type, frame_idx, in_zone=True)
        val = validate_and_correct_indian_plate(raw_text)
        sharpness = estimate_sharpness(crop) if crop is not None else 0.0

        # Track the sharpest readable crop for display
        if crop is not None and crop.size > 0:
            crop_score = (confidence * 0.7) + (min(sharpness, 400.0) / 400.0) * 0.3
            if crop_score > st.best_crop_score:
                st.best_crop_score = crop_score
                st.best_crop = crop.copy()
                st.plate_category = classify_indian_plate_color(crop)
                if val.normalized:
                    st.best_frame_text = val.normalized
                    st.best_frame_conf = float(confidence)

        if not val.normalized or confidence < self.min_ocr_confidence:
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
            crop=None,  # keep only best_crop in memory
        )
        st.observations.append(obs)
        if len(st.observations) > self.max_history_per_track:
            st.observations.pop(0)

        self._recompute_vote(st, frame_idx)
        return st

    def _recompute_vote(self, st: TrackState, frame_idx: int) -> None:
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

        # 2. Character-position consensus check for dominant plate length
        len_scores: dict[int, float] = defaultdict(float)
        for obs in st.observations:
            len_scores[len(obs.normalized_text)] += obs.confidence
        dom_len = max(len_scores.items(), key=lambda kv: kv[1])[0]
        same_len_obs = [o for o in st.observations if len(o.normalized_text) == dom_len]

        if len(same_len_obs) >= 3:
            consensus_chars = []
            pos_agreements: list[float] = []
            for pos in range(dom_len):
                ch_weights: dict[str, float] = defaultdict(float)
                pos_total = 0.0
                for o in same_len_obs:
                    ch_weights[o.normalized_text[pos]] += o.confidence
                    pos_total += o.confidence
                best_ch, best_ch_w = max(ch_weights.items(), key=lambda kv: kv[1])
                consensus_chars.append(best_ch)
                pos_agreements.append(best_ch_w / max(pos_total, 1e-6))
            consensus_str = "".join(consensus_chars)
            cons_val = validate_and_correct_indian_plate(consensus_str)
            winner_val = validate_and_correct_indian_plate(winner)
            used_consensus = False
            if cons_val.is_valid and not winner_val.is_valid:
                winner = cons_val.normalized
                used_consensus = True
            elif cons_val.is_valid and winner_val.is_valid:
                winner = cons_val.normalized
                used_consensus = True
            char_agreement = sum(pos_agreements) / max(len(pos_agreements), 1)
        else:
            used_consensus = False
            char_agreement = 0.0

        final_val = validate_and_correct_indian_plate(winner)
        agreement = max(win_score / max(total_score, 1e-6), char_agreement if used_consensus else 0.0)
        mean_obs_conf = sum(o.confidence for o in same_len_obs) / max(len(same_len_obs), 1) if used_consensus else avg_conf
        combined_conf = min(0.99, max(0.0, 0.55 * min(mean_obs_conf, 1.0) + 0.45 * agreement))

        st.voted_text = final_val.normalized
        st.voted_formatted = final_val.formatted
        st.voted_confidence = combined_conf
        st.format_type = final_val.format_type

        if (
            st.status != "LOCKED"
            and len(st.observations) >= self.min_reads_to_lock
            and (combined_conf >= self.lock_confidence or final_val.is_valid and len(st.observations) >= self.min_reads_to_lock + 2)
        ):
            st.status = "LOCKED"
            st.locked_frame = frame_idx

    def finalize_stale_tracks(self, frame_idx: int) -> list[TrackState]:
        """Close tracks that entered the monitoring zone and have disappeared."""
        closed: list[TrackState] = []
        for st in self.tracks.values():
            if st.logged or not st.ever_in_zone:
                continue
            age = frame_idx - st.last_seen_frame
            if age < self.missing_frames_to_close:
                continue

            if st.voted_text:
                st.status = "LOCKED"
                st.locked_frame = st.locked_frame or st.last_seen_frame
            else:
                st.status = "NO_READ"
            st.logged = True
            closed.append(st)
        return closed

    def active_in_zone_count(self, frame_idx: int, active_window: int = 3) -> int:
        return sum(
            1
            for st in self.tracks.values()
            if st.in_zone and (frame_idx - st.last_seen_frame) <= active_window
        )
