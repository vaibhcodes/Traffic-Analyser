"""Phase 11 validation harness: ONNX equivalence guard, config freeze & status reporting.

Never fabricates predictions or metrics. Unmeasured evaluations are always labeled `NOT MEASURED`.

Usage:
  python tools/phase11_validation.py --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def compare_onnx_to_native(
    native_outputs: list[dict[str, Any]],
    onnx_outputs: list[dict[str, Any]],
    native_ms: list[float],
    onnx_ms: list[float],
    *,
    conf_tol: float = 0.05,
) -> dict[str, Any]:
    """Verify prediction equivalence between native and ONNX outputs before claiming speedup."""
    if len(native_outputs) != len(onnx_outputs):
        return {
            "equivalent": False,
            "speedup_valid": False,
            "reason": "output_count_mismatch",
            "exact_agreement": 0.0,
            "max_conf_diff": None,
            "speedup_ratio": None,
        }
    if not native_outputs:
        return {
            "equivalent": False,
            "speedup_valid": False,
            "reason": "no_samples",
            "exact_agreement": None,
            "max_conf_diff": None,
            "speedup_ratio": None,
        }

    matches = 0
    max_diff = 0.0
    for n_out, o_out in zip(native_outputs, onnx_outputs):
        if str(n_out.get("text", "")).strip() == str(o_out.get("text", "")).strip():
            matches += 1
        diff = abs(float(n_out.get("conf", 0.0)) - float(o_out.get("conf", 0.0)))
        max_diff = max(max_diff, diff)

    agreement = matches / float(len(native_outputs))
    equivalent = (agreement == 1.0) and (max_diff <= conf_tol)

    n_mean = float(np.mean(native_ms)) if native_ms else None
    o_mean = float(np.mean(onnx_ms)) if onnx_ms else None
    speedup = (n_mean / o_mean) if (equivalent and n_mean and o_mean and o_mean > 0) else None

    return {
        "equivalent": equivalent,
        "speedup_valid": bool(equivalent and speedup is not None),
        "reason": None if equivalent else "prediction_mismatch",
        "exact_agreement": round(agreement, 6),
        "max_conf_diff": round(max_diff, 6),
        "native_mean_ms": round(n_mean, 4) if n_mean is not None else None,
        "onnx_mean_ms": round(o_mean, 4) if o_mean is not None else None,
        "speedup_ratio": round(speedup, 4) if speedup is not None else None,
    }


def freeze_selected_config(config: dict[str, Any], out_path: str | Path) -> dict[str, Any]:
    """Write a frozen settings snapshot with SHA-256 digest before independent test evaluation."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    frozen = {
        "schema": "numbernetra-phase11-frozen-config-v1",
        "config_sha256": digest,
        "config": config,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    return frozen


def generate_phase11_status_report(
    *,
    observed_results: list[dict[str, Any]],
    blocked_runs: list[dict[str, Any]],
    debug_runs: list[dict[str, Any]],
    planned_work: list[str],
) -> dict[str, Any]:
    """Separate observed results, blocked runs, debug runs, and planned work honestly."""
    return {
        "schema": "numbernetra-phase11-status-v1",
        "status": "MEASURED" if observed_results else "NOT MEASURED",
        "observed_results": list(observed_results),
        "blocked_runs": list(blocked_runs),
        "debug_runs": list(debug_runs),
        "planned_work": list(planned_work),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 11 validation status report generator")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()
    report = generate_phase11_status_report(
        observed_results=[],
        blocked_runs=[{"name": "real_authorized_replay", "reason": "no authorized footage, weights, or ML runtime installed"}],
        debug_runs=[],
        planned_work=[
            "best_single_frame_vs_multi_frame_voting",
            "raw_vs_corrected_text",
            "full_frame_vs_per_vehicle_localization",
            "ocr_budget_sweep",
            "onnx_vs_native_equivalence_and_latency",
            "single_frozen_test_run",
        ],
    )
    text = json.dumps(report, indent=2)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
