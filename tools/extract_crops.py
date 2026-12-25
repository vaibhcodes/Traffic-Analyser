"""Extract varied, deduplicated Indian plate crops + manifest CSV from CCTV video.

Manifest columns:
  filename,video,camera,track_id,frame,width,height,sharpness,dhash,plate_category,one_or_two_line

Rules:
  - Keeps only a few varied crops per vehicle track (`--max-per-track`).
  - Drops near-duplicate frames using 64-bit perceptual difference hash (`dhash`).

Usage:
  python tools/extract_crops.py --source path/to/indian_cctv.mp4 --camera cam01 --out datasets/indian_ocr/crops
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.detector import VehicleAndPlateDetector
from src.preprocess import (
    classify_indian_plate_color,
    estimate_sharpness,
    is_two_line_plate,
)

MANIFEST_FIELDS = [
    "filename",
    "video",
    "camera",
    "track_id",
    "frame",
    "width",
    "height",
    "sharpness",
    "dhash",
    "plate_category",
    "one_or_two_line",
]


def compute_dhash(img: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual difference hash (dhash) for near-duplicate detection."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def select_varied_crops(
    candidates: list[dict[str, Any]],
    max_per_track: int = 5,
    dedup_hamming: int = 6,
) -> list[dict[str, Any]]:
    """Keep up to `max_per_track` sharp, non-near-duplicate crops per track."""
    # Sort sharpest first so best quality representative wins each near-duplicate cluster
    ordered = sorted(candidates, key=lambda c: float(c["sharpness"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        h_val = int(cand["dhash_int"])
        if any(hamming_distance(h_val, int(k["dhash_int"])) <= dedup_hamming for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_per_track:
            break
    kept.sort(key=lambda c: int(c["frame"]))
    return kept


def extract_crops(
    source: str,
    out_dir: str,
    camera: str = "unknown",
    frame_step: int = 5,
    max_per_track: int = 5,
    max_crops: int = 2000,
    dedup_hamming: int = 6,
    vehicle_model: str = "yolo11n.pt",
    plate_model: str | None = "models/indian_plate_yolo.pt",
    debug_heuristic: bool = False,
) -> int:
    src_path = Path(source)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    detector = VehicleAndPlateDetector(
        vehicle_model_path=vehicle_model,
        plate_model_path=plate_model,
        debug_heuristic=debug_heuristic,
    )

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {source}")

    video_name = src_path.name
    stem = src_path.stem.replace(" ", "_")
    by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_step == 0:
                vehicles = detector.detect_and_track_vehicles(frame)
                for v in vehicles:
                    pdet = detector.detect_plate_in_vehicle(frame, v.bbox)
                    if pdet is None:
                        continue
                    px1, py1, px2, py2 = pdet.bbox
                    crop = frame[py1:py2, px1:px2]
                    if crop.size == 0:
                        continue
                    h, w = crop.shape[:2]
                    dhash_int = compute_dhash(crop)
                    sharp = estimate_sharpness(crop)
                    by_track[v.track_id].append(
                        {
                            "crop": crop.copy(),
                            "video": video_name,
                            "camera": camera,
                            "track_id": v.track_id,
                            "frame": frame_idx,
                            "width": w,
                            "height": h,
                            "sharpness": round(sharp, 2),
                            "dhash_int": dhash_int,
                            "dhash": f"{dhash_int:016x}",
                            "plate_category": classify_indian_plate_color(crop),
                            "one_or_two_line": "two" if is_two_line_plate(crop) else "one",
                        }
                    )
            frame_idx += 1
    finally:
        cap.release()

    manifest_rows: list[dict[str, Any]] = []
    saved = 0
    for tid in sorted(by_track):
        chosen = select_varied_crops(
            by_track[tid],
            max_per_track=max_per_track,
            dedup_hamming=dedup_hamming,
        )
        for item in chosen:
            if saved >= max_crops:
                break
            fname = f"{stem}_t{tid:04d}_f{item['frame']:06d}.jpg"
            cv2.imwrite(str(out_path / fname), item["crop"], [cv2.IMWRITE_JPEG_QUALITY, 95])
            manifest_rows.append(
                {
                    "filename": fname,
                    "video": item["video"],
                    "camera": item["camera"],
                    "track_id": item["track_id"],
                    "frame": item["frame"],
                    "width": item["width"],
                    "height": item["height"],
                    "sharpness": item["sharpness"],
                    "dhash": item["dhash"],
                    "plate_category": item["plate_category"],
                    "one_or_two_line": item["one_or_two_line"],
                }
            )
            saved += 1
        if saved >= max_crops:
            break

    manifest_path = out_path.parent / "manifest.csv"
    write_header = not manifest_path.exists()
    with open(manifest_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Saved {saved} varied crops to {out_path} and appended manifest: {manifest_path}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract varied, deduplicated Indian plate crops")
    parser.add_argument("--source", required=True, help="Input authorized Indian CCTV video path")
    parser.add_argument("--camera", default="unknown", help="Camera ID/name stored in manifest")
    parser.add_argument("--out", default="datasets/indian_ocr/crops", help="Output crops folder")
    parser.add_argument("--step", type=int, default=5, help="Process every Nth frame")
    parser.add_argument("--max-per-track", type=int, default=5, help="Max varied crops kept per vehicle")
    parser.add_argument("--max-crops", type=int, default=2000, help="Maximum total crops to save")
    parser.add_argument("--dedup-hamming", type=int, default=6, help="dhash Hamming threshold for near-duplicates")
    parser.add_argument("--vehicle-model", default="yolo11n.pt", help="YOLO vehicle detector path")
    parser.add_argument("--plate-model", default="models/indian_plate_yolo.pt", help="Custom plate YOLO model path")
    parser.add_argument("--debug-heuristic", action="store_true", help="Allow debug-only edge plate localizer")
    args = parser.parse_args()

    extract_crops(
        source=args.source,
        out_dir=args.out,
        camera=args.camera,
        frame_step=args.step,
        max_per_track=args.max_per_track,
        max_crops=args.max_crops,
        dedup_hamming=args.dedup_hamming,
        vehicle_model=args.vehicle_model,
        plate_model=args.plate_model,
        debug_heuristic=args.debug_heuristic,
    )


if __name__ == "__main__":
    main()
