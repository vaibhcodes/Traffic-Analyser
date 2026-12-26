"""Detector comparison & selection utilities (small-plate recall + speed, NOT mAP alone)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from eval.metrics import DetBox, box_iou

PLATE_WIDTH_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<48", 0.0, 48.0),
    ("48-59", 48.0, 60.0),
    ("60-99", 60.0, 100.0),
    ("100-149", 100.0, 150.0),
    ("150+", 150.0, float("inf")),
)


def _width_bucket_name(width_px: float) -> str:
    for name, lo, hi in PLATE_WIDTH_BUCKETS:
        if lo <= width_px < hi:
            return name
    return "150+"


def compute_plate_recall_by_width_and_gates(
    gt_boxes: list[DetBox],
    pred_boxes: list[DetBox],
    *,
    min_width: float = 48.0,
    min_height: float = 16.0,
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Report recall by original plate width before/after size gates, plus height failures."""
    preds_raw_by_frame: dict[int, list[DetBox]] = {}
    preds_gated_by_frame: dict[int, list[DetBox]] = {}
    height_failures = 0

    for p in pred_boxes:
        pw = p.bbox[2] - p.bbox[0]
        ph = p.bbox[3] - p.bbox[1]
        preds_raw_by_frame.setdefault(p.frame_idx, []).append(p)
        if ph < min_height:
            height_failures += 1
        if pw >= min_width and ph >= min_height:
            preds_gated_by_frame.setdefault(p.frame_idx, []).append(p)

    before_hits: dict[str, int] = {name: 0 for name, _, _ in PLATE_WIDTH_BUCKETS}
    after_hits: dict[str, int] = {name: 0 for name, _, _ in PLATE_WIDTH_BUCKETS}
    totals: dict[str, int] = {name: 0 for name, _, _ in PLATE_WIDTH_BUCKETS}

    for g in gt_boxes:
        gw = g.bbox[2] - g.bbox[0]
        bucket = _width_bucket_name(gw)
        totals[bucket] += 1
        if any(box_iou(g.bbox, p.bbox) >= iou_thresh for p in preds_raw_by_frame.get(g.frame_idx, [])):
            before_hits[bucket] += 1
        if any(box_iou(g.bbox, p.bbox) >= iou_thresh for p in preds_gated_by_frame.get(g.frame_idx, [])):
            after_hits[bucket] += 1

    before_recall = {
        k: (before_hits[k] / totals[k] if totals[k] > 0 else None) for k, _, _ in PLATE_WIDTH_BUCKETS
    }
    after_recall = {
        k: (after_hits[k] / totals[k] if totals[k] > 0 else None) for k, _, _ in PLATE_WIDTH_BUCKETS
    }
    return {
        "totals": totals,
        "before_gates": before_recall,
        "after_gates": after_recall,
        "min_width": min_width,
        "min_height": min_height,
        "height_failures": height_failures,
    }


def write_experiment_config(
    *,
    out_dir: str | Path,
    run_name: str,
    weights: str,
    imgsz: int,
    seed: int = 42,
    classes: dict[int, str] | None = None,
) -> Path:
    """Write a reproducible per-experiment YAML config with fixed seed and class metadata."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cfg_path = out_p / f"{run_name}.yaml"
    payload = {
        "run_name": run_name,
        "weights": weights,
        "imgsz": int(imgsz),
        "seed": int(seed),
        "deterministic": True,
        "classes": classes or {0: "plate_one_line", 1: "plate_two_line"},
    }
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return cfg_path


@dataclass(frozen=True)
class DetectorRunResult:
    name: str
    task: str  # "plate" | "vehicle"
    imgsz: int | None
    mode: str | None  # "full_frame" | "per_vehicle" | None
    small_plate_recall: float | None
    mAP50: float | None
    mAP50_95: float | None
    fps: float | None
    p50_ms: float | None
    p95_ms: float | None


def compute_small_plate_recall(
    gt_boxes: list[DetBox],
    pred_boxes: list[DetBox],
    *,
    small_width_px: float = 60.0,
    iou_thresh: float = 0.5,
) -> float | None:
    """Recall specifically on ground-truth plates narrower than `small_width_px`."""
    small_gt = [g for g in gt_boxes if (g.bbox[2] - g.bbox[0]) < small_width_px]
    if not small_gt:
        return None

    preds_by_frame: dict[int, list[DetBox]] = {}
    for p in pred_boxes:
        preds_by_frame.setdefault(p.frame_idx, []).append(p)

    matched_hits = 0
    for g in small_gt:
        cands = preds_by_frame.get(g.frame_idx, [])
        if any(box_iou(g.bbox, p.bbox) >= iou_thresh for p in cands):
            matched_hits += 1
    return matched_hits / len(small_gt)


def select_best_plate_detector(
    runs: list[DetectorRunResult],
    *,
    min_fps: float = 15.0,
) -> DetectorRunResult | None:
    """Choose the best plate detector using small-plate recall and speed (not mAP alone).

    Filters runs meeting `min_fps` (if measured), then maximizes:
      0.75 * small_plate_recall + 0.25 * normalized_fps
    """
    measured = [
        r for r in runs
        if r.task == "plate" and r.small_plate_recall is not None and r.fps is not None
    ]
    if not measured:
        return None

    eligible = [r for r in measured if (r.fps or 0.0) >= min_fps] or measured
    max_fps = max((r.fps or 0.0) for r in eligible) or 1.0

    def score(r: DetectorRunResult) -> float:
        return 0.75 * float(r.small_plate_recall or 0.0) + 0.25 * (float(r.fps or 0.0) / max_fps)

    return max(eligible, key=score)


def _fmt_metric(v: Any) -> str:
    if v is None:
        return "not measured"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def render_comparison_table(runs: list[DetectorRunResult]) -> str:
    """Render a Markdown before/after comparison table with truthful 'not measured' cells."""
    lines = [
        "| Model | Task | imgsz | Mode | Small-Plate Recall | mAP50 | mAP50-95 | FPS | p50 (ms) | p95 (ms) |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in runs:
        lines.append(
            f"| `{r.name}` | `{r.task}` | `{r.imgsz or '-'}` | `{r.mode or '-'}` "
            f"| `{_fmt_metric(r.small_plate_recall)}` | `{_fmt_metric(r.mAP50)}` "
            f"| `{_fmt_metric(r.mAP50_95)}` | `{_fmt_metric(r.fps)}` "
            f"| `{_fmt_metric(r.p50_ms)}` | `{_fmt_metric(r.p95_ms)}` |"
        )
    return "\n".join(lines)
