"""Extract Indian number plate crops from CCTV video for custom PaddleOCR fine-tuning.

Usage:
  python tools/extract_crops.py --source path/to/indian_cctv.mp4 --out datasets/indian_ocr/crops --step 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.detector import VehicleAndPlateDetector


def extract_crops(
    source: str,
    out_dir: str,
    frame_step: int = 5,
    max_crops: int = 2000,
    vehicle_model: str = "yolo11n.pt",
    plate_model: str | None = "models/indian_plate_yolo.pt",
) -> int:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    detector = VehicleAndPlateDetector(
        vehicle_model_path=vehicle_model,
        plate_model_path=plate_model,
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {source}")

    stem = Path(source).stem.replace(" ", "_")
    frame_idx = 0
    saved = 0
    try:
        while saved < max_crops:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_step == 0:
                vehicles = detector.detect_and_track_vehicles(frame)
                for idx, v in enumerate(vehicles):
                    pdet = detector.detect_plate_in_vehicle(frame, v.bbox)
                    if pdet is None:
                        continue
                    px1, py1, px2, py2 = pdet.bbox
                    crop = frame[py1:py2, px1:px2]
                    if crop.size == 0:
                        continue
                    fname = f"{stem}_{frame_idx:06d}_{idx}.jpg"
                    cv2.imwrite(str(out_path / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    saved += 1
                    if saved >= max_crops:
                        break
            frame_idx += 1
    finally:
        cap.release()

    # Create blank labels.txt starter if not present
    labels_file = out_path.parent / "labels.txt"
    if not labels_file.exists():
        crops = sorted(p.name for p in out_path.glob("*.jpg"))
        labels_file.write_text("\n".join(f"{name}\t" for name in crops) + "\n", encoding="utf-8")
        print(f"Created starter labels file: {labels_file}")

    print(f"Saved {saved} crops to {out_path}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Indian plate crops from CCTV video")
    parser.add_argument("--source", required=True, help="Input CCTV video path")
    parser.add_argument("--out", default="datasets/indian_ocr/crops", help="Output crops folder")
    parser.add_argument("--step", type=int, default=5, help="Process every Nth frame")
    parser.add_argument("--max-crops", type=int, default=2000, help="Maximum crops to save")
    parser.add_argument("--vehicle-model", default="yolo11n.pt", help="YOLO vehicle detector path")
    parser.add_argument("--plate-model", default="models/indian_plate_yolo.pt", help="Custom plate YOLO model path")
    args = parser.parse_args()

    extract_crops(
        source=args.source,
        out_dir=args.out,
        frame_step=args.step,
        max_crops=args.max_crops,
        vehicle_model=args.vehicle_model,
        plate_model=args.plate_model,
    )


if __name__ == "__main__":
    main()
