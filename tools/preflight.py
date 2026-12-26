"""Reproducible preflight diagnostic check before running real inference.

Verifies (without implicit network downloads or exposing private paths):
  - Config validity (`src.config.load_and_validate_config`)
  - Video decode, codec, frame count, and positive FPS metadata
  - Output MP4 writer usability
  - Free disk space
  - CPU & GPU availability reported independently
  - Installed ML dependency versions
  - Required model artifacts per explicit mode:
      vehicle_only | generic_ocr | custom_ocr | full_anpr

Usage:
  python tools/preflight.py --config config.yaml --source path/to/authorized.mp4 --mode full_anpr
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.config import load_and_validate_config
from src.stream import is_live_source

VALID_MODES = ("vehicle_only", "generic_ocr", "custom_ocr", "full_anpr")
DEPS_TO_CHECK = ("cv2", "numpy", "yaml", "fastapi", "uvicorn", "torch", "ultralytics", "lap", "lapx", "paddle", "paddleocr", "onnxruntime")


def _safe_name(path_str: str | None) -> str:
    """Return basename only so private directories are never printed."""
    if not path_str:
        return "<unset>"
    if is_live_source(path_str):
        return "<live_stream>"
    return Path(path_str).name


def _pkg_version(name: str) -> str | None:
    if not importlib.util.find_spec(name):
        return None
    dist_map = {"cv2": "opencv-python", "yaml": "PyYAML", "paddle": "paddlepaddle"}
    dist = dist_map.get(name, name)
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "installed (version unknown)"


def inspect_dependencies_and_device() -> dict[str, Any]:
    deps = {p: _pkg_version(p) for p in DEPS_TO_CHECK}
    gpu_available = False
    gpu_name: str | None = None
    if deps.get("torch"):
        try:
            import torch  # type: ignore

            gpu_available = bool(torch.cuda.is_available())
            if gpu_available:
                gpu_name = str(torch.cuda.get_device_name(0))
        except (ImportError, RuntimeError):
            gpu_available = False

    paddle_gpu: bool | None = None
    if deps.get("paddle"):
        try:
            import paddle  # type: ignore

            paddle_gpu = bool(paddle.device.is_compiled_with_cuda())
        except (ImportError, RuntimeError, AttributeError):
            paddle_gpu = False

    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "gpu_torch_cuda": gpu_available,
        "gpu_name": gpu_name,
        "gpu_paddle_cuda": paddle_gpu,
        "dependencies": deps,
    }


def inspect_video_source(source: str | None) -> dict[str, Any]:
    if not source:
        return {"ok": False, "error": "No source provided.", "source": "<unset>"}
    if is_live_source(source):
        return {"ok": True, "source": "<live_stream>", "is_live": True, "note": "Live stream skipped offline decode."}

    p = Path(source)
    if not p.exists():
        return {"ok": False, "source": p.name, "error": f"Source video missing: {p.name}"}

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {"ok": False, "source": p.name, "error": f"Could not open video: {p.name}"}

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or "unknown"
        ok, frame = cap.read()
    finally:
        cap.release()

    if not ok or frame is None:
        return {"ok": False, "source": p.name, "error": "Failed to decode frame 0."}
    if not math.isfinite(fps) or fps <= 0.0:
        return {
            "ok": False,
            "source": p.name,
            "error": f"Invalid or zero FPS metadata ({fps}). Re-encode with explicit constant frame rate.",
        }

    h, w = frame.shape[:2]
    return {
        "ok": True,
        "source": p.name,
        "is_live": False,
        "codec": fourcc,
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "frame_count": frames,
    }


def check_output_writer(out_dir: str | Path | None = None) -> dict[str, Any]:
    target = Path(out_dir) if out_dir else Path("outputs")
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=str(target), delete=False) as tf:
        probe_path = Path(tf.name)
    try:
        writer = cv2.VideoWriter(str(probe_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
        opened = bool(writer.isOpened())
        if opened:
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
        writer.release()
        if not opened:
            return {"ok": False, "error": "cv2.VideoWriter failed to open mp4v test file."}
        size = probe_path.stat().st_size if probe_path.exists() else 0
        if size <= 0:
            return {"ok": False, "error": "Output writer produced an empty file."}
        return {"ok": True, "codec": "mp4v", "probe_bytes": size}
    finally:
        probe_path.unlink(missing_ok=True)


def check_disk_space(path: str | Path = ".", min_free_mb: int = 200) -> dict[str, Any]:
    usage = shutil.disk_usage(str(path))
    free_mb = round(usage.free / (1024 * 1024), 1)
    return {
        "ok": free_mb >= min_free_mb,
        "free_mb": free_mb,
        "min_required_mb": min_free_mb,
    }


def _check_paddle_rec_dir(model_dir_str: str | None) -> tuple[bool, list[str], dict[str, Any]]:
    issues: list[str] = []
    meta: dict[str, Any] = {"model_dir": _safe_name(model_dir_str), "dict_size": None}
    if not model_dir_str:
        issues.append("Missing models.paddle_rec_model_dir (created in Phase 08).")
        return False, issues, meta

    md = Path(model_dir_str)
    if not md.exists():
        issues.append(f"Missing custom OCR dir '{md.name}' (created in Phase 08: OCR training/export).")
        return False, issues, meta

    has_graph = (md / "inference.json").exists() or (md / "inference.pdmodel").exists()
    has_params = (md / "inference.pdiparams").exists()
    yml = md / "inference.yml"
    if not has_graph:
        issues.append(f"Incompatible OCR dir '{md.name}': missing inference.json / inference.pdmodel.")
    if not has_params:
        issues.append(f"Incompatible OCR dir '{md.name}': missing inference.pdiparams.")
    if not yml.exists():
        issues.append(f"Incompatible OCR dir '{md.name}': missing inference.yml.")
    else:
        cfg = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        char_dict = (cfg.get("PostProcess") or {}).get("character_dict")
        if not char_dict:
            issues.append(f"Incompatible OCR dir '{md.name}': inference.yml missing PostProcess.character_dict.")
        else:
            meta["dict_size"] = len(char_dict)

    return len(issues) == 0, issues, meta


def check_model_artifacts(cfg: dict[str, Any], *, mode: str = "full_anpr") -> dict[str, Any]:
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_MODES}.")

    m = cfg["models"]
    missing: list[str] = []
    checked: dict[str, Any] = {"mode": mode}

    if mode in ("vehicle_only", "full_anpr"):
        v_path = m.get("vehicle_model")
        v_exists = bool(v_path and Path(v_path).exists())
        checked["vehicle_model"] = {"name": _safe_name(v_path), "exists": v_exists}
        if not v_exists:
            missing.append(
                f"Missing vehicle weights '{_safe_name(v_path)}' (provide local file; no implicit download)."
            )

    if mode == "full_anpr":
        p_path = m.get("plate_model")
        p_exists = bool(p_path and Path(p_path).exists())
        checked["plate_model"] = {"name": _safe_name(p_path), "exists": p_exists}
        if not p_exists:
            missing.append(
                f"Missing plate detector weights '{_safe_name(p_path)}' (created in Phase 07: plate detector training)."
            )

    if mode in ("custom_ocr", "full_anpr"):
        ok_rec, rec_issues, rec_meta = _check_paddle_rec_dir(m.get("paddle_rec_model_dir"))
        checked["custom_ocr"] = {**rec_meta, "ok": ok_rec, "label": "custom_trained_ocr"}
        missing.extend(rec_issues)

    if mode == "generic_ocr":
        checked["generic_ocr"] = {
            "model_name": m.get("paddle_model_name"),
            "label": "generic_pretrained_baseline (NOT custom trained)",
        }

    return {"ok": len(missing) == 0, "checked": checked, "missing": missing}


def run_preflight(
    config_path: str,
    source: str | None = None,
    *,
    mode: str = "full_anpr",
    probe_writer_dir: str | None = None,
) -> dict[str, Any]:
    cfg = load_and_validate_config(config_path)
    env = inspect_dependencies_and_device()
    video = inspect_video_source(source) if source else {"ok": False, "error": "No --source provided."}
    writer = check_output_writer(probe_writer_dir)
    disk = check_disk_space(".")
    artifacts = check_model_artifacts(cfg, mode=mode)

    overall = bool(video["ok"] and writer["ok"] and disk["ok"] and artifacts["ok"])
    return {
        "overall_ok": overall,
        "mode": mode,
        "config": {"ok": True, "name": Path(config_path).name},
        "environment": env,
        "video": video,
        "writer": writer,
        "disk": disk,
        "artifacts": artifacts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NumberNetra preflight diagnostics (no downloads)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--source", default=None, help="Authorized local video or stream URL")
    parser.add_argument("--mode", choices=VALID_MODES, default="full_anpr")
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    args = parser.parse_args()

    report = run_preflight(args.config, args.source, mode=args.mode)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"PREFLIGHT mode={report['mode']} overall_ok={report['overall_ok']}")
        env = report["environment"]
        print(f"  CPU: {env['cpu']} | Python: {env['python']}")
        print(f"  GPU (PyTorch CUDA): {env['gpu_torch_cuda']} | GPU (Paddle CUDA): {env['gpu_paddle_cuda']}")
        print(f"  Video: {report['video']}")
        print(f"  Writer: {report['writer']}")
        print(f"  Disk: {report['disk']}")
        if report["artifacts"]["missing"]:
            print("  Missing / incompatible artifacts:")
            for item in report["artifacts"]["missing"]:
                print(f"    - {item}")
    if not report["overall_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
