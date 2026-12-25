"""Small interactive labeling helper for per-video ground-truth CSV files.

Schema written:
  vehicle_id,first_frame,last_frame,plate_text,plate_width_px,one_or_two_line,day_or_night,readable

Usage:
  python eval/label_ground_truth.py --video path/to/indian_val.mp4 --out eval/ground_truth/indian_val.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

FIELDNAMES = [
    "vehicle_id",
    "first_frame",
    "last_frame",
    "plate_text",
    "plate_width_px",
    "one_or_two_line",
    "day_or_night",
    "readable",
]


def label_video(video_path: str, out_csv: str) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()

    print(f"Labeling helper for {video_path} ({total_frames} frames)")
    print("Press Enter with empty vehicle_id to finish.\n")

    rows: list[dict[str, str]] = []
    while True:
        vid = input("vehicle_id (blank to quit): ").strip()
        if not vid:
            break
        first_frame = input("first_frame: ").strip()
        last_frame = input("last_frame: ").strip()
        readable = input("readable (yes/no) [yes]: ").strip().lower() or "yes"
        plate_text = "" if readable != "yes" else input("plate_text (raw ground truth): ").strip().upper()
        plate_width_px = input("plate_width_px: ").strip()
        one_or_two = input("one_or_two_line (one/two) [one]: ").strip().lower() or "one"
        day_or_night = input("day_or_night (day/night) [day]: ").strip().lower() or "day"

        if readable not in ("yes", "no"):
            raise ValueError("readable must be 'yes' or 'no'")
        if one_or_two not in ("one", "two"):
            raise ValueError("one_or_two_line must be 'one' or 'two'")
        if day_or_night not in ("day", "night"):
            raise ValueError("day_or_night must be 'day' or 'night'")

        rows.append(
            {
                "vehicle_id": vid,
                "first_frame": first_frame,
                "last_frame": last_frame,
                "plate_text": plate_text,
                "plate_width_px": plate_width_px,
                "one_or_two_line": one_or_two,
                "day_or_night": day_or_night,
                "readable": readable,
            }
        )
        print(f"  Recorded vehicle {vid}.\n")

    if not rows:
        print("No rows entered; nothing written.")
        return

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Appended {len(rows)} rows to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ground-truth CSV labeling helper")
    parser.add_argument("--video", required=True, help="Authorized Indian CCTV video path")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()
    label_video(args.video, args.out)


if __name__ == "__main__":
    main()
