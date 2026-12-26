"""Detector-independent full-frame sampler for unbiased initial ground-truth labeling.

Samples frames purely by frame stride (NO YOLO / NO OCR calls) so missed vehicles,
empty frames, and hard negatives are preserved for detector training and evaluation.

Usage:
  python tools/sample_frames.py --video path/to/authorized.mp4 --video-id vid_001 --out datasets/frames --step 30
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

FIELDS = ["video_id", "frame_index", "frame_origin", "source_timestamp_sec", "orig_width", "orig_height", "filename"]


def sample_full_frames(
    video_path: str,
    video_id: str,
    out_dir: str,
    step: int = 30,
    max_frames: int = 300,
) -> int:
    if step < 1:
        raise ValueError("step must be >= 1")
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    rows: list[dict[str, object]] = []
    fidx = 0
    saved = 0
    try:
        while saved < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if fidx % step == 0:
                h, w = frame.shape[:2]
                fname = f"{video_id}_f{fidx:06d}.jpg"
                cv2.imwrite(str(out_p / fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append(
                    {
                        "video_id": video_id,
                        "frame_index": fidx,
                        "frame_origin": "0-indexed",
                        "source_timestamp_sec": round(fidx / max(fps, 1e-6), 4),
                        "orig_width": w,
                        "orig_height": h,
                        "filename": fname,
                    }
                )
                saved += 1
            fidx += 1
    finally:
        cap.release()

    index_csv = out_p / f"{video_id}_frames.csv"
    with open(index_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Sampled {saved} unbiased full frames -> {out_p} (index: {index_csv})")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample full frames without any detector bias")
    parser.add_argument("--video", required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--out", default="datasets/frames")
    parser.add_argument("--step", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args()
    sample_full_frames(args.video, args.video_id, args.out, step=args.step, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
