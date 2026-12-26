"""Explicit private prediction-to-ground-truth matching (video + time + geometry).

Rules:
  - NEVER assumes tracker `track_id` equals ground-truth `vehicle_id`.
  - NEVER uses OCR text to choose the matching ground-truth vehicle.
  - Fails clearly if spatial geometry is missing and no independently reviewed mapping is given.
"""

from __future__ import annotations

from typing import Any

from eval.metrics import box_iou


def _time_overlap_ratio(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start) + 1)
    if inter <= 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start) + 1
    return inter / float(max(union, 1))


def _normalize_frame_bboxes(raw: Any) -> dict[int, tuple[float, float, float, float]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[int, tuple[float, float, float, float]] = {}
    for k, v in raw.items():
        if v is None or len(v) != 4:
            continue
        out[int(k)] = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
    return out


def _has_geometry(track: dict[str, Any]) -> bool:
    bbox = track.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return True
    return bool(_normalize_frame_bboxes(track.get("frame_bboxes")))


def _spatial_similarity(gt: dict[str, Any], pred: dict[str, Any]) -> float:
    """Compute trajectory IoU when both have `frame_bboxes`, else representative box IoU."""
    g_traj = _normalize_frame_bboxes(gt.get("frame_bboxes"))
    p_traj = _normalize_frame_bboxes(pred.get("frame_bboxes"))
    if g_traj and p_traj:
        shared = set(g_traj) & set(p_traj)
        if not shared:
            return 0.0
        return sum(box_iou(p_traj[f], g_traj[f]) for f in shared) / float(len(shared))

    gb = gt.get("bbox")
    pb = pred.get("bbox")
    if not gb or not pb:
        return 0.0
    return box_iou(
        (float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3])),
        (float(gb[0]), float(gb[1]), float(gb[2]), float(gb[3])),
    )


def match_predictions_to_gt(
    gt_tracks: list[dict[str, Any]],
    pred_tracks: list[dict[str, Any]],
    *,
    manual_mapping: dict[tuple[str, int | str], str | None] | None = None,
    min_time_overlap: float = 0.20,
    min_iou: float = 0.30,
) -> list[dict[str, Any]]:
    """Deterministically assign each prediction track to at most one GT vehicle (1-to-1).

    Uses `(video_id, time_overlap, spatial_trajectory_iou)` ONLY — never OCR text.
    """
    for g in gt_tracks:
        if not str(g.get("video_id", "")).strip():
            raise ValueError("GT track missing required 'video_id' field.")
    for p in pred_tracks:
        if not str(p.get("video_id", "")).strip():
            raise ValueError("Prediction track missing required 'video_id' field.")

    if manual_mapping is not None:
        out: list[dict[str, Any]] = []
        for p in pred_tracks:
            vid = str(p["video_id"])
            item = dict(p)
            inst = p.get("track_instance")
            if inst is not None and (vid, str(inst)) in manual_mapping:
                item["matched_vehicle_id"] = manual_mapping[(vid, str(inst))]
            elif "track_id" in p:
                item["matched_vehicle_id"] = manual_mapping.get((vid, int(p["track_id"])))
            else:
                item["matched_vehicle_id"] = None
            out.append(item)
        return out

    # Require spatial geometry on all tracks when no manual reviewed mapping is supplied
    for g in gt_tracks:
        if not _has_geometry(g):
            raise ValueError(
                "GT track missing spatial geometry ('bbox' or 'frame_bboxes'). Supply an "
                "independently reviewed manual_mapping or add track geometry sidecar before evaluation."
            )
    for p in pred_tracks:
        if not _has_geometry(p):
            raise ValueError(
                "Prediction track missing spatial geometry ('bbox' or 'frame_bboxes'). Supply an "
                "independently reviewed manual_mapping or add track geometry sidecar before evaluation."
            )

    candidates: list[tuple[float, float, str, str, str, int, int]] = []
    for p_idx, p in enumerate(pred_tracks):
        p_vid = str(p["video_id"])
        p_key = str(p.get("track_instance", p.get("track_id", p_idx)))
        ps, pe = int(p["first_frame"]), int(p["last_frame"])
        for g_idx, g in enumerate(gt_tracks):
            g_vid = str(g["video_id"])
            if g_vid != p_vid:
                continue
            gs, ge = int(g["first_frame"]), int(g["last_frame"])
            t_ov = _time_overlap_ratio(ps, pe, gs, ge)
            if t_ov < min_time_overlap:
                continue
            iou = _spatial_similarity(g, p)
            if iou < min_iou:
                continue
            score = 0.55 * iou + 0.45 * t_ov
            g_id = str(g["vehicle_id"])
            candidates.append((-score, -iou, p_vid, p_key, g_id, p_idx, g_idx))

    candidates.sort()
    used_preds: set[int] = set()
    used_gt: set[int] = set()
    assigned: dict[int, str] = {}

    for _neg_score, _neg_iou, _p_vid, _p_key, g_id, p_idx, g_idx in candidates:
        if p_idx in used_preds or g_idx in used_gt:
            continue
        used_preds.add(p_idx)
        used_gt.add(g_idx)
        assigned[p_idx] = g_id

    results: list[dict[str, Any]] = []
    for p_idx, p in enumerate(pred_tracks):
        item = dict(p)
        item["matched_vehicle_id"] = assigned.get(p_idx)
        results.append(item)
    return results
