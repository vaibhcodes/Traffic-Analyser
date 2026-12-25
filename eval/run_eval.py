"""Evaluation runner writing eval/results/<date>_<git-sha>.json and .md.

Never invents metrics: any stage without ground-truth input is recorded as "not measured".
Never tunes thresholds on test videos; keep separate validation vs test CSV folders.

Usage:
  python eval/run_eval.py --split test --gt-csv path/to/gt.csv --pred-json path/to/preds.json
  python eval/run_eval.py --split baseline
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

from eval.metrics import (
    DetBox,
    bootstrap_vehicle_cis,
    compute_breakdowns,
    compute_detection_metrics,
    compute_end_to_end_metrics,
    compute_ocr_metrics,
    compute_speed_metrics,
    detect_hardware,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip() or "nogit"
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def _fmt(val: Any) -> str:
    if val is None:
        return "not measured"
    if isinstance(val, float):
        return f"{val:.4f}"
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return f"[{val[0]:.4f}, {val[1]:.4f}]"
    return str(val)


def load_gt_csv(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# Evaluation Report — {report['date']} (`{report['git_sha']}`)",
        "",
        f"- **Split:** `{report['split']}`",
        "- **Policy:** Do not tune thresholds on `test` videos; use separate `validation` videos.",
        f"- **Hardware:** `{report['hardware'].get('processor')}` | GPU: `{report['hardware'].get('gpu') or 'none'}` | Python `{report['hardware'].get('python')}`",
        "",
    ]

    det = report.get("detection")
    lines.append("## 1. Detection (Vehicle & Plate)")
    if not det:
        lines.append("- Status: **not measured**")
    else:
        lines.extend([
            f"- Precision@0.5: `{_fmt(det['precision_50'])}`",
            f"- Recall@0.5: `{_fmt(det['recall_50'])}`",
            f"- F1@0.5: `{_fmt(det['f1_50'])}`",
            f"- mAP50: `{_fmt(det['mAP50'])}`",
            f"- mAP50-95: `{_fmt(det['mAP50_95'])}`",
        ])
    lines.append("")

    ocr = report.get("ocr")
    lines.append("## 2. OCR on Cropped Plates")
    if not ocr:
        lines.append("- Status: **not measured**")
    else:
        b = ocr["before_correction"]
        a = ocr["after_correction"]
        lines.extend([
            f"- Exact-plate accuracy (before correction): `{_fmt(b['exact_accuracy'])}`",
            f"- CER (before correction): `{_fmt(b['cer'])}`",
            f"- Exact-plate accuracy (after correction): `{_fmt(a['exact_accuracy'])}`",
            f"- CER (after correction): `{_fmt(a['cer'])}`",
        ])
    lines.append("")

    e2e = report.get("end_to_end")
    lines.append("## 3. End-to-End (One Decision per Vehicle)")
    if not e2e:
        lines.append("- Status: **not measured**")
    else:
        cis = report.get("confidence_intervals_95", {})
        lines.extend([
            f"- TP: `{e2e['tp']}` | FP: `{e2e['fp']}` | FN: `{e2e['fn']}`",
            f"- Precision: `{_fmt(e2e['precision'])}` (95% CI: `{_fmt(cis.get('precision'))}`)",
            f"- Recall: `{_fmt(e2e['recall'])}` (95% CI: `{_fmt(cis.get('recall'))}`)",
            f"- F1: `{_fmt(e2e['f1'])}` (95% CI: `{_fmt(cis.get('f1'))}`)",
            f"- REVIEW rate: `{_fmt(e2e['review_rate'])}` (`{e2e['review_count']}/{e2e['total_decisions']}`)",
            f"- ID switches: `{e2e['id_switches']}`",
        ])
    lines.append("")

    speed = report.get("speed")
    lines.append("## 4. Speed & Latency")
    if not speed:
        lines.append("- Status: **not measured**")
    else:
        lines.append(f"- FPS: `{_fmt(speed.get('fps'))}`")
        for stage, st in speed.get("stages", {}).items():
            lines.append(f"- `{stage}`: p50=`{_fmt(st['p50_ms'])}` ms, p95=`{_fmt(st['p95_ms'])}` ms")
    lines.append("")

    notes = report.get("notes")
    if notes:
        lines.append("## Notes")
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")
    return "\n".join(lines)


def run_eval(
    split: str = "baseline",
    gt_csv: str | None = None,
    pred_json: str | None = None,
    ocr_json: str | None = None,
    det_json: str | None = None,
    latency_json: str | None = None,
    out_dir: str = "eval/results",
    n_bootstrap: int = 1000,
) -> tuple[Path, Path]:
    today = dt.date.today().isoformat()
    sha = _git_sha()

    report: dict[str, Any] = {
        "date": today,
        "git_sha": sha,
        "split": split,
        "hardware": detect_hardware(),
        "detection": None,
        "ocr": None,
        "end_to_end": None,
        "breakdowns": None,
        "confidence_intervals_95": None,
        "speed": None,
        "notes": [],
    }

    if gt_csv and pred_json:
        gt_vehicles = load_gt_csv(gt_csv)
        pred_vehicles = json.loads(Path(pred_json).read_text(encoding="utf-8"))
        report["end_to_end"] = compute_end_to_end_metrics(gt_vehicles, pred_vehicles)
        report["breakdowns"] = compute_breakdowns(gt_vehicles, pred_vehicles)
        report["confidence_intervals_95"] = bootstrap_vehicle_cis(
            gt_vehicles, pred_vehicles, n_bootstrap=n_bootstrap
        )
    else:
        report["notes"].append(
            "End-to-end metrics are not measured: no authorized Indian ground-truth CSV + predictions provided."
        )

    if ocr_json:
        samples = json.loads(Path(ocr_json).read_text(encoding="utf-8"))
        report["ocr"] = compute_ocr_metrics(samples)
    else:
        report["notes"].append("OCR metrics are not measured: no labeled crop evaluation file provided.")

    if det_json:
        det_data = json.loads(Path(det_json).read_text(encoding="utf-8"))
        gt_b = [DetBox(**b) for b in det_data["gt"]]
        pr_b = [DetBox(**b) for b in det_data["pred"]]
        report["detection"] = compute_detection_metrics(gt_b, pr_b)
    else:
        report["notes"].append("Detection metrics are not measured: no labeled box evaluation file provided.")

    if latency_json:
        lat_data = json.loads(Path(latency_json).read_text(encoding="utf-8"))
        report["speed"] = compute_speed_metrics(lat_data)
    else:
        report["notes"].append("Speed/latency metrics are not measured: no timing trace provided.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = f"{today}_{sha}"
    json_file = out_path / f"{stem}.json"
    md_file = out_path / f"{stem}.md"

    json_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_file.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"Wrote {json_file} and {md_file}")
    return json_file, md_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Indian ANPR evaluation report")
    parser.add_argument("--split", default="baseline", choices=["val", "test", "baseline"])
    parser.add_argument("--gt-csv", default=None)
    parser.add_argument("--pred-json", default=None)
    parser.add_argument("--ocr-json", default=None)
    parser.add_argument("--det-json", default=None)
    parser.add_argument("--latency-json", default=None)
    parser.add_argument("--out-dir", default="eval/results")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    run_eval(
        split=args.split,
        gt_csv=args.gt_csv,
        pred_json=args.pred_json,
        ocr_json=args.ocr_json,
        det_json=args.det_json,
        latency_json=args.latency_json,
        out_dir=args.out_dir,
        n_bootstrap=args.bootstrap,
    )


if __name__ == "__main__":
    main()
