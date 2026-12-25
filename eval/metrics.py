"""Pure evaluation metrics for Indian ANPR (detection, OCR, end-to-end, speed, CIs).

All unmeasured metrics return None (serialized as "not measured" in reports).
"""

from __future__ import annotations

import platform
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.indian_plates import clean_plate_text, validate_and_correct_indian_plate


# ---------------------------------------------------------------------------
# Basic string / edit distance helpers
# ---------------------------------------------------------------------------
def levenshtein_distance(a: str, b: str) -> int:
    """Standard Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def align_chars(ref: str, hyp: str) -> list[tuple[str, str]]:
    """Align reference and hypothesis strings via Needleman-Wunsch (gap='-')."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + sub, dp[i - 1][j] + 1, dp[i][j - 1] + 1)

    pairs: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + sub:
                pairs.append((ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((ref[i - 1], "-"))
            i -= 1
        else:
            pairs.append(("-", hyp[j - 1]))
            j -= 1
    pairs.reverse()
    return pairs


def _safe_div(num: float, den: float) -> float | None:
    return (num / den) if den > 0 else None


def _prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    if p is None or r is None or (p + r) == 0:
        f1 = 0.0 if (tp + fp + fn) > 0 else None
    else:
        f1 = 2 * p * r / (p + r)
    return p, r, f1


# ---------------------------------------------------------------------------
# 1. Detection Metrics (IoU 0.5 P/R/F1, mAP50, mAP50-95)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DetBox:
    frame_idx: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    label: str = "plate"
    conf: float = 1.0


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _average_precision_at_iou(
    gt_boxes: list[DetBox],
    pred_boxes: list[DetBox],
    iou_thresh: float,
) -> tuple[float | None, int, int, int]:
    """Compute VOC/all-point AP and TP/FP/FN at a given IoU threshold for a single class."""
    n_gt = len(gt_boxes)
    if n_gt == 0:
        return None, 0, len(pred_boxes), 0

    gt_by_frame: dict[int, list[DetBox]] = defaultdict(list)
    for g in gt_boxes:
        gt_by_frame[g.frame_idx].append(g)

    matched: dict[int, list[bool]] = {f: [False] * len(gs) for f, gs in gt_by_frame.items()}
    preds_sorted = sorted(pred_boxes, key=lambda p: p.conf, reverse=True)

    tps = np.zeros(len(preds_sorted), dtype=np.float64)
    fps = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, pred in enumerate(preds_sorted):
        candidates = gt_by_frame.get(pred.frame_idx, [])
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(candidates):
            if matched[pred.frame_idx][j]:
                continue
            iou = box_iou(pred.bbox, gt.bbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_thresh:
            tps[idx] = 1.0
            matched[pred.frame_idx][best_j] = True
        else:
            fps[idx] = 1.0

    tp_total = int(tps.sum())
    fp_total = int(fps.sum())
    fn_total = n_gt - tp_total

    if len(preds_sorted) == 0:
        return 0.0, 0, 0, n_gt

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / float(n_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # All-point interpolated AP (COCO-style continuous envelope)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))
    return ap, tp_total, fp_total, fn_total


def compute_detection_metrics(
    gt_boxes: list[DetBox],
    pred_boxes: list[DetBox],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Compute precision/recall/F1 at IoU 0.5, mAP50, and mAP50-95 across labels."""
    if not gt_boxes:
        return {
            "precision_50": None,
            "recall_50": None,
            "f1_50": None,
            "mAP50": None,
            "mAP50_95": None,
            "per_class": {},
        }

    labels = sorted({g.label for g in gt_boxes})
    thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    per_class: dict[str, Any] = {}
    ap50_list: list[float] = []
    ap50_95_list: list[float] = []
    tp50 = fp50 = fn50 = 0

    for lbl in labels:
        g_lbl = [g for g in gt_boxes if g.label == lbl]
        p_lbl = [p for p in pred_boxes if p.label == lbl]
        ap50, tp, fp, fn = _average_precision_at_iou(g_lbl, p_lbl, iou_thresh)
        p, r, f1 = _prf(tp, fp, fn)
        aps: list[float] = []
        for t in thresholds:
            ap_t, _, _, _ = _average_precision_at_iou(g_lbl, p_lbl, t)
            if ap_t is not None:
                aps.append(ap_t)
        ap_mean = float(np.mean(aps)) if aps else None
        per_class[lbl] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision_50": p,
            "recall_50": r,
            "f1_50": f1,
            "ap50": ap50,
            "ap50_95": ap_mean,
        }
        tp50 += tp
        fp50 += fp
        fn50 += fn
        if ap50 is not None:
            ap50_list.append(ap50)
        if ap_mean is not None:
            ap50_95_list.append(ap_mean)

    p50, r50, f1_50 = _prf(tp50, fp50, fn50)
    return {
        "precision_50": p50,
        "recall_50": r50,
        "f1_50": f1_50,
        "mAP50": float(np.mean(ap50_list)) if ap50_list else None,
        "mAP50_95": float(np.mean(ap50_95_list)) if ap50_95_list else None,
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# 2. OCR Metrics on Cropped Plates (before & after Indian format correction)
# ---------------------------------------------------------------------------
def _compute_ocr_stage(refs: list[str], preds: list[str]) -> dict[str, Any]:
    if not refs:
        return {
            "count": 0,
            "exact_accuracy": None,
            "cer": None,
            "confusion_matrix": {},
        }
    exact = 0
    total_edits = 0
    total_chars = 0
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for ref, pred in zip(refs, preds):
        if pred == ref:
            exact += 1
        total_edits += levenshtein_distance(ref, pred)
        total_chars += len(ref)
        for rc, pc in align_chars(ref, pred):
            if rc != pc:
                confusion[rc][pc] += 1

    return {
        "count": len(refs),
        "exact_accuracy": exact / len(refs),
        "cer": (total_edits / total_chars) if total_chars > 0 else None,
        "confusion_matrix": {k: dict(v) for k, v in sorted(confusion.items())},
    }


def compute_ocr_metrics(samples: list[dict[str, str]]) -> dict[str, Any]:
    """Each sample: {'true_plate': '...', 'raw_pred': '...'}."""
    refs = [clean_plate_text(s["true_plate"]) for s in samples]
    raw_preds = [clean_plate_text(s["raw_pred"]) for s in samples]
    corr_preds = [validate_and_correct_indian_plate(s["raw_pred"]).normalized for s in samples]
    return {
        "before_correction": _compute_ocr_stage(refs, raw_preds),
        "after_correction": _compute_ocr_stage(refs, corr_preds),
    }


# ---------------------------------------------------------------------------
# 3. End-to-End Vehicle-Level Metrics
# ---------------------------------------------------------------------------
def width_bucket(plate_width_px: float) -> str:
    if plate_width_px < 60:
        return "<60px"
    if plate_width_px < 100:
        return "60-99px"
    if plate_width_px < 150:
        return "100-149px"
    return ">=150px"


def compute_end_to_end_metrics(
    gt_vehicles: list[dict[str, Any]],
    pred_vehicles: list[dict[str, Any]],
) -> dict[str, Any]:
    """One decision per vehicle.

    gt_vehicles item:
      vehicle_id, plate_text, readable ('yes'|'no'|bool),
      optional: day_or_night, one_or_two_line, plate_width_px
    pred_vehicles item:
      matched_vehicle_id (or None if unmatched), status ('LOCKED'|'REVIEW'|'NO_READ'),
      plate_text, optional: track_id
    """
    gt_by_id = {str(g["vehicle_id"]): g for g in gt_vehicles}
    preds_by_gt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unmatched_preds: list[dict[str, Any]] = []

    for p in pred_vehicles:
        mid = p.get("matched_vehicle_id")
        if mid is not None and str(mid) in gt_by_id:
            preds_by_gt[str(mid)].append(p)
        else:
            unmatched_preds.append(p)

    tp = fp = fn = review_count = id_switches = 0
    total_decisions = len(pred_vehicles)

    # Track ID switches: multiple distinct track_ids matched to the same GT vehicle
    for vid, matched_list in preds_by_gt.items():
        tids = {m.get("track_id") for m in matched_list if m.get("track_id") is not None}
        if len(tids) > 1:
            id_switches += len(tids) - 1

    # Count unmatched predictions
    for p in unmatched_preds:
        status = str(p.get("status", "")).upper()
        if status == "LOCKED":
            fp += 1
        elif status == "REVIEW":
            review_count += 1

    # Evaluate each GT vehicle
    for vid, gt in gt_by_id.items():
        readable = str(gt.get("readable", "yes")).strip().lower() in ("yes", "true", "1")
        true_plate = clean_plate_text(str(gt.get("plate_text", "")))
        matched_list = preds_by_gt.get(vid, [])

        has_correct_lock = False
        for p in matched_list:
            status = str(p.get("status", "")).upper()
            pred_plate = clean_plate_text(str(p.get("plate_text", "")))
            if status == "REVIEW":
                review_count += 1
            elif status == "LOCKED":
                if readable and pred_plate == true_plate:
                    has_correct_lock = True
                    tp += 1
                else:
                    fp += 1

        if readable and not has_correct_lock:
            fn += 1

    precision, recall, f1 = _prf(tp, fp, fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "review_count": review_count,
        "review_rate": _safe_div(review_count, total_decisions),
        "id_switches": id_switches,
        "total_gt_vehicles": len(gt_by_id),
        "total_decisions": total_decisions,
    }


def compute_breakdowns(
    gt_vehicles: list[dict[str, Any]],
    pred_vehicles: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Break end-to-end metrics down by day/night, one/two line, and plate width."""
    gt_by_id = {str(g["vehicle_id"]): g for g in gt_vehicles}
    dimensions: dict[str, Callable[[dict[str, Any]], str]] = {
        "day_or_night": lambda g: str(g.get("day_or_night", "unknown")).lower(),
        "one_or_two_line": lambda g: str(g.get("one_or_two_line", "unknown")).lower(),
        "plate_width": lambda g: width_bucket(float(g.get("plate_width_px", 0.0))),
    }
    out: dict[str, dict[str, Any]] = {}
    for dim_name, key_fn in dimensions.items():
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in gt_vehicles:
            groups[key_fn(g)].append(g)
        dim_res: dict[str, Any] = {}
        for grp_val, grp_gt in sorted(groups.items()):
            grp_ids = {str(g["vehicle_id"]) for g in grp_gt}
            grp_preds = [
                p for p in pred_vehicles
                if p.get("matched_vehicle_id") is not None and str(p["matched_vehicle_id"]) in grp_ids
                and str(p["matched_vehicle_id"]) in gt_by_id
            ]
            dim_res[grp_val] = compute_end_to_end_metrics(grp_gt, grp_preds)
        out[dim_name] = dim_res
    return out


# ---------------------------------------------------------------------------
# 4. Bootstrap 95% Confidence Intervals (resampling vehicles)
# ---------------------------------------------------------------------------
def bootstrap_vehicle_cis(
    gt_vehicles: list[dict[str, Any]],
    pred_vehicles: list[dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float] | None]:
    """Compute 95% CIs for precision, recall, and F1 by resampling GT vehicles with replacement."""
    if not gt_vehicles:
        return {"precision": None, "recall": None, "f1": None}

    preds_by_gt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pred_vehicles:
        mid = p.get("matched_vehicle_id")
        if mid is not None:
            preds_by_gt[str(mid)].append(p)

    rng = random.Random(seed)
    n = len(gt_vehicles)
    p_vals: list[float] = []
    r_vals: list[float] = []
    f1_vals: list[float] = []

    for _ in range(n_bootstrap):
        sample_gt: list[dict[str, Any]] = []
        sample_preds: list[dict[str, Any]] = []
        for idx in range(n):
            g = gt_vehicles[rng.randrange(n)]
            orig_id = str(g["vehicle_id"])
            synth_id = f"{orig_id}__b{idx}"
            g_copy = dict(g)
            g_copy["vehicle_id"] = synth_id
            sample_gt.append(g_copy)
            for p in preds_by_gt.get(orig_id, []):
                p_copy = dict(p)
                p_copy["matched_vehicle_id"] = synth_id
                sample_preds.append(p_copy)
        m = compute_end_to_end_metrics(sample_gt, sample_preds)
        if m["precision"] is not None:
            p_vals.append(m["precision"])
        if m["recall"] is not None:
            r_vals.append(m["recall"])
        if m["f1"] is not None:
            f1_vals.append(m["f1"])

    def _ci(vals: list[float]) -> tuple[float, float] | None:
        if not vals:
            return None
        lo = float(np.percentile(vals, 100.0 * (alpha / 2.0)))
        hi = float(np.percentile(vals, 100.0 * (1.0 - alpha / 2.0)))
        return (round(lo, 4), round(hi, 4))

    return {"precision": _ci(p_vals), "recall": _ci(r_vals), "f1": _ci(f1_vals)}


# ---------------------------------------------------------------------------
# 5. Speed & Latency Summary + Hardware Info
# ---------------------------------------------------------------------------
def compute_speed_metrics(stage_latencies_ms: dict[str, list[float]]) -> dict[str, Any]:
    """Compute FPS and p50/p95 latency (ms) per pipeline stage."""
    stages: dict[str, dict[str, float | None]] = {}
    for stage, vals in stage_latencies_ms.items():
        if not vals:
            stages[stage] = {"p50_ms": None, "p95_ms": None, "mean_ms": None}
            continue
        arr = np.asarray(vals, dtype=np.float64)
        stages[stage] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "mean_ms": round(float(np.mean(arr)), 3),
        }

    total_vals = stage_latencies_ms.get("total", [])
    fps = None
    if total_vals:
        mean_ms = float(np.mean(total_vals))
        fps = round(1000.0 / mean_ms, 2) if mean_ms > 0 else None

    return {
        "fps": fps,
        "stages": stages,
        "hardware": detect_hardware(),
    }


def detect_hardware() -> dict[str, Any]:
    hw: dict[str, Any] = {
        "os": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "gpu": None,
    }
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            hw["gpu"] = torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError):
        hw["gpu"] = None
    return hw
