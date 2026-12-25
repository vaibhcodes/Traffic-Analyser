"""Experiment helpers for OCR model selection, layer-load auditing, ablations & PR threshold tuning."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OCRRunResult:
    model_name: str
    val_exact_acc: float | None
    val_cer: float | None
    cpu_ms: float | None
    gpu_ms: float | None
    skipped_layers: tuple[str, ...] = ()


def parse_loaded_layers_log(log_text: str) -> dict[str, Any]:
    """Audit PaddleOCR pretrained weight load logs for skipped or mismatched layers.

    Detects common head-reset warnings when switching to a 36-class plate dictionary.
    """
    loaded_ok = bool(re.search(r"load pretrain successful", log_text, re.IGNORECASE))
    skipped: list[str] = []
    for line in log_text.splitlines():
        if re.search(r"(shape.*not match|skip.*param|not loaded|size mismatch|missing key)", line, re.IGNORECASE):
            skipped.append(line.strip())

    head_reset = any(re.search(r"(head|ctc|nrtr|fc|cls)", s, re.IGNORECASE) for s in skipped)
    return {
        "loaded_ok": loaded_ok,
        "skipped_count": len(skipped),
        "skipped_lines": skipped,
        "head_reset_detected": head_reset,
    }


def select_ocr_model(
    runs: list[OCRRunResult],
    *,
    use_gpu: bool = False,
    max_latency_ms: float = 50.0,
) -> OCRRunResult | None:
    """Pick the best OCR model using validation exact-plate accuracy and latency."""
    valid = []
    for r in runs:
        lat = r.gpu_ms if use_gpu else r.cpu_ms
        if r.val_exact_acc is not None and lat is not None:
            valid.append((r, lat))
    if not valid:
        return None

    eligible = [(r, lat) for r, lat in valid if lat <= max_latency_ms] or valid
    max_lat = max(lat for _, lat in eligible) or 1.0

    def score(item: tuple[OCRRunResult, float]) -> float:
        r, lat = item
        speed_score = 1.0 - (lat / max_lat) * 0.5
        return 0.80 * float(r.val_exact_acc or 0.0) + 0.20 * speed_score

    return max(eligible, key=score)[0]


def evaluate_preprocessing_ablation(
    baseline_val_acc: float,
    variant_accs: dict[str, float],
    *,
    min_gain: float = 0.002,
) -> dict[str, Any]:
    """Keep ONLY individual preprocessing steps that strictly beat the baseline on val."""
    kept: list[str] = []
    dropped: list[str] = []
    deltas: dict[str, float] = {}

    for name, acc in sorted(variant_accs.items()):
        delta = acc - baseline_val_acc
        deltas[name] = round(delta, 5)
        if delta >= min_gain:
            kept.append(name)
        else:
            dropped.append(name)

    return {
        "baseline_val_acc": baseline_val_acc,
        "deltas": deltas,
        "kept": kept,
        "dropped": dropped,
    }


def choose_lock_threshold_from_pr(
    confidences: list[float],
    is_correct: list[bool],
    *,
    target_precision: float = 0.95,
) -> dict[str, Any]:
    """Choose the lowest lock confidence threshold achieving precision >= target_precision.

    Maximizes recall subject to precision >= target_precision on the validation set.
    """
    if not confidences or len(confidences) != len(is_correct):
        return {
            "threshold": None,
            "precision": None,
            "recall": None,
            "curve": [],
            "target_met": False,
        }

    total_pos = sum(1 for c in is_correct if c)
    if total_pos == 0:
        return {
            "threshold": None,
            "precision": 0.0,
            "recall": 0.0,
            "curve": [],
            "target_met": False,
        }

    unique_thresholds = sorted({round(float(c), 4) for c in confidences}, reverse=True)
    curve: list[dict[str, float]] = []
    best_meeting: dict[str, float] | None = None

    for th in unique_thresholds:
        selected = [ok for s, ok in zip(confidences, is_correct) if s >= th]
        tp = sum(1 for ok in selected if ok)
        prec = tp / len(selected) if selected else 0.0
        rec = tp / total_pos
        pt = {"threshold": th, "precision": round(prec, 4), "recall": round(rec, 4)}
        curve.append(pt)
        if prec >= target_precision and (
            best_meeting is None
            or rec > best_meeting["recall"]
            or (rec == best_meeting["recall"] and th < best_meeting["threshold"])
        ):
            best_meeting = pt

    if best_meeting is not None:
        return {**best_meeting, "curve": curve, "target_met": True}

    return {
        "threshold": None,
        "precision": max(pt["precision"] for pt in curve),
        "recall": None,
        "curve": curve,
        "target_met": False,
    }
