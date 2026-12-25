"""Benchmark ONNX Runtime recognition latency vs baseline (prints 'not measured' if unavailable).

Usage:
  python tools/benchmark_onnx.py --onnx models/indian_plate_rec.onnx --runs 50
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def benchmark_onnx(onnx_path: str, runs: int = 50, height: int = 48, width: int = 192) -> dict:
    p = Path(onnx_path)
    if not p.exists():
        print(f"ONNX benchmark: not measured (file not found: {p})")
        return {"status": "not measured", "reason": f"missing file: {p}"}

    try:
        import onnxruntime as ort  # type: ignore
    except ImportError:
        print("ONNX benchmark: not measured (onnxruntime not installed)")
        return {"status": "not measured", "reason": "onnxruntime not installed"}

    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    dummy = np.zeros((1, 3, height, width), dtype=np.float32)

    # Warmup
    for _ in range(5):
        sess.run(None, {inp.name: dummy})

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: dummy})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    res = {
        "status": "measured",
        "runs": runs,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(float(1000.0 / max(np.mean(arr), 1e-6)), 2),
    }
    print(f"ONNX benchmark: {res}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ONNX model latency")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()
    benchmark_onnx(args.onnx, runs=args.runs)


if __name__ == "__main__":
    main()
