"""Experiment helpers for OCR model selection, layer-load auditing, ablations & PR threshold tuning."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from eval.metrics import levenshtein_distance
from src.indian_plates import clean_plate_text, validate_and_correct_indian_plate

AMBIGUOUS_SERIES_ALTERNATES: dict[str, tuple[str, ...]] = {
    "0": ("D", "Q"),
    "1": ("L", "T"),
}


def find_ambiguous_series_rewrites(raw_text: str) -> list[str]:
    """Return plausible valid Indian plates when '0' (D/Q) or '1' (L/T) sits in a series slot."""
    cleaned = clean_plate_text(raw_text)
    if len(cleaned) < 8:
        return [cleaned] if cleaned else []

    # Candidate series index ranges: standard (4..len-4), Delhi 1-digit (3..len-4)
    series_start = 3 if (cleaned.startswith("DL") and len(cleaned) >= 9 and cleaned[2].isdigit() and not cleaned[3].isdigit()) else 4
    series_end = len(cleaned) - 4
    if series_end <= series_start:
        return [cleaned]

    options: list[tuple[str, ...]] = []
    for i, ch in enumerate(cleaned):
        if series_start <= i < series_end and ch in AMBIGUOUS_SERIES_ALTERNATES:
            options.append(AMBIGUOUS_SERIES_ALTERNATES[ch])
        else:
            options.append((ch,))

    results: list[str] = []

    def _expand(pos: int, acc: list[str]) -> None:
        if len(results) >= 16:
            return
        if pos == len(options):
            cand = "".join(acc)
            if cand not in results:
                results.append(cand)
            return
        for ch in options[pos]:
            acc.append(ch)
            _expand(pos + 1, acc)
            acc.pop()

    _expand(0, [])
    return results


def evaluate_correction_impact(samples: list[dict[str, str]]) -> dict[str, Any]:
    """Measure exact match & CER before/after rule correction, including corrupted reads."""
    if not samples:
        return {
            "sample_count": 0,
            "before_exact_acc": None,
            "after_exact_acc": None,
            "before_cer": None,
            "after_cer": None,
            "fixed_by_correction": 0,
            "correct_reads_corrupted": 0,
            "ambiguous_count": 0,
        }

    before_exact = after_exact = 0
    before_edits = after_edits = total_chars = 0
    fixed = corrupted = ambiguous = 0

    for s in samples:
        ref = clean_plate_text(s["true_plate"])
        raw = clean_plate_text(s["raw_pred"])
        val = validate_and_correct_indian_plate(raw)
        corr = val.normalized
        if len(find_ambiguous_series_rewrites(raw)) > 1:
            ambiguous += 1

        raw_ok = raw == ref
        corr_ok = corr == ref
        before_exact += int(raw_ok)
        after_exact += int(corr_ok)
        if not raw_ok and corr_ok:
            fixed += 1
        elif raw_ok and not corr_ok:
            corrupted += 1

        before_edits += levenshtein_distance(ref, raw)
        after_edits += levenshtein_distance(ref, corr)
        total_chars += len(ref)

    n = len(samples)
    return {
        "sample_count": n,
        "before_exact_acc": before_exact / n,
        "after_exact_acc": after_exact / n,
        "before_cer": (before_edits / total_chars) if total_chars > 0 else None,
        "after_cer": (after_edits / total_chars) if total_chars > 0 else None,
        "fixed_by_correction": fixed,
        "correct_reads_corrupted": corrupted,
        "ambiguous_count": ambiguous,
    }


def compare_manual_vs_detector_crops(
    manual_samples: list[dict[str, str]],
    detector_samples: list[dict[str, str]],
) -> dict[str, Any]:
    """Separate recognition failures (manual crop wrong) from localization failures."""
    man_map = {s["id"]: s for s in manual_samples}
    det_map = {s["id"]: s for s in detector_samples}
    shared_ids = sorted(set(man_map) & set(det_map))
    if not shared_ids:
        return {
            "total_paired": 0,
            "manual_exact_acc": None,
            "detector_exact_acc": None,
            "localization_failures": 0,
            "recognition_failures": 0,
        }

    man_ok_cnt = det_ok_cnt = loc_fail = rec_fail = 0
    for sid in shared_ids:
        ref = clean_plate_text(man_map[sid]["true_plate"])
        m_ok = clean_plate_text(man_map[sid]["pred"]) == ref
        d_ok = clean_plate_text(det_map[sid]["pred"]) == ref
        man_ok_cnt += int(m_ok)
        det_ok_cnt += int(d_ok)
        if m_ok and not d_ok:
            loc_fail += 1
        elif not m_ok:
            rec_fail += 1

    n = len(shared_ids)
    return {
        "total_paired": n,
        "manual_exact_acc": man_ok_cnt / n,
        "detector_exact_acc": det_ok_cnt / n,
        "localization_failures": loc_fail,
        "recognition_failures": rec_fail,
    }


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
