"""Interactive tool to draw a monitoring zone rectangle per camera and save to config.yaml.

Usage:
  python tools/draw_zone.py --source path/to/cam01.mp4 --camera cam01 --config config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml


def save_camera_zone(
    config_path: str | Path,
    camera: str,
    rect_norm: list[float],
    *,
    also_set_default: bool = False,
) -> None:
    x1, y1, x2, y2 = (round(float(v), 4) for v in rect_norm)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"Invalid normalized zone rect: {rect_norm}")

    cfg_p = Path(config_path)
    with open(cfg_p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mz = cfg.setdefault("monitoring_zone", {})
    cams = mz.setdefault("cameras", {})
    cams[camera] = [x1, y1, x2, y2]
    if also_set_default:
        mz["rect"] = [x1, y1, x2, y2]

    with open(cfg_p, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Saved zone for camera '{camera}': {[x1, y1, x2, y2]} -> {cfg_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw monitoring zone per camera")
    parser.add_argument("--source", required=True, help="Video file or camera frame source")
    parser.add_argument("--camera", required=True, help="Camera ID key under monitoring_zone.cameras")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set-default", action="store_true", help="Also update monitoring_zone.rect")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame from: {args.source}")

    h, w = frame.shape[:2]
    roi = cv2.selectROI(f"Select Zone ({args.camera}) - ENTER to save, ESC to cancel", frame, fromCenter=False)
    cv2.destroyAllWindows()
    x, y, rw, rh = roi
    if rw <= 0 or rh <= 0:
        print("Cancelled (no zone selected).")
        return

    norm = [x / w, y / h, (x + rw) / w, (y + rh) / h]
    save_camera_zone(args.config, args.camera, norm, also_set_default=args.set_default)


if __name__ == "__main__":
    main()
