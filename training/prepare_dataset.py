"""Prepare Indian Number Plate Dataset for PaddleOCR PP-OCRv5 Mobile Fine-Tuning.

Features:
  - Validates labels against Indian MoRTH / BH / Temporary formats
  - Leak-free train/val split grouped by UNIQUE PLATE (no same vehicle in both train & val)
  - MAX_PER_PLATE capping to prevent dominating vehicles from biasing training
  - Optional CCTV degradation augmentation (motion blur, Gaussian blur, low-res, glare, JPEG artifacts)
  - Outputs train.txt, val.txt, dict.txt (36 chars: 0-9, A-Z)

Usage:
  python training/prepare_dataset.py --data-dir datasets/indian_ocr --out-dir datasets/indian_ocr/prepared --augment 2
"""

from __future__ import annotations

import argparse
import collections
import random
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.indian_plates import clean_plate_text, validate_and_correct_indian_plate

DICT_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def apply_cctv_augmentation(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic blurry CCTV degradations to a clean plate crop."""
    out = img.copy()

    # 1. Motion blur
    if rng.random() < 0.55:
        k = rng.choice([3, 5, 7])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.7:
            kernel[k // 2, :] = 1.0 / k  # horizontal motion blur
        else:
            np.fill_diagonal(kernel, 1.0 / k)
        out = cv2.filter2D(out, -1, kernel)

    # 2. Defocus Gaussian blur
    if rng.random() < 0.50:
        sigma = rng.uniform(0.6, 1.6)
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)

    # 3. Low-res CCTV downsample -> upsample
    if rng.random() < 0.50:
        h, w = out.shape[:2]
        scale = rng.uniform(0.38, 0.70)
        small = cv2.resize(out, (max(12, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 4. Brightness / contrast shift (night vs headlight glare)
    if rng.random() < 0.65:
        alpha = rng.uniform(0.70, 1.35)
        beta = rng.uniform(-25, 25)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 5. MPEG / JPEG compression artifacts
    if rng.random() < 0.60:
        q = rng.randint(28, 70)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return out


def prepare_dataset(
    data_dir: str,
    out_dir: str,
    val_frac: float = 0.12,
    max_per_plate: int = 50,
    seed: int = 42,
    augment_copies: int = 0,
    require_valid_indian: bool = False,
) -> dict[str, int]:
    d_path = Path(data_dir)
    o_path = Path(out_dir)
    crops_dir = d_path / "crops"
    labels_file = d_path / "labels.txt"
    if not labels_file.exists():
        raise FileNotFoundError(f"labels.txt not found at {labels_file}")

    rows: list[tuple[str, str]] = []
    skipped = 0
    invalid_format = 0
    missing = 0

    for line in labels_file.read_text(encoding="utf-8").splitlines():
        name, _, raw_text = line.partition("\t")
        name = name.strip()
        if not name:
            continue
        if raw_text.strip() in ("", "-"):
            skipped += 1
            continue
        cleaned = clean_plate_text(raw_text)
        if not cleaned:
            skipped += 1
            continue
        val = validate_and_correct_indian_plate(cleaned)
        if not val.is_valid:
            invalid_format += 1
            if require_valid_indian:
                continue
        if not (crops_dir / name).exists():
            missing += 1
            continue
        rows.append((name, val.normalized if val.is_valid else cleaned))

    plates = collections.Counter(t for _, t in rows)
    rng = random.Random(seed)
    uniq = sorted(plates)
    rng.shuffle(uniq)
    n_val = max(3, round(len(uniq) * val_frac)) if len(uniq) >= 12 else max(1, len(uniq) // 5)
    val_plates = set(uniq[:n_val])

    val_items = [(f"crops/{n}", t) for n, t in rows if t in val_plates]
    train_all = [(n, t) for n, t in rows if t not in val_plates]

    by_plate: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for n, t in train_all:
        by_plate[t].append((n, t))

    train_selected: list[tuple[str, str]] = []
    for t, lst in by_plate.items():
        rng.shuffle(lst)
        train_selected.extend(lst[:max_per_plate] if max_per_plate else lst)

    train_items: list[tuple[str, str]] = [(f"crops/{n}", t) for n, t in train_selected]

    # Optional CCTV blur augmentation for training set only
    aug_count = 0
    if augment_copies > 0:
        aug_dir = o_path / "aug_crops"
        aug_dir.mkdir(parents=True, exist_ok=True)
        for n, t in train_selected:
            src_img = cv2.imread(str(crops_dir / n))
            if src_img is None:
                continue
            stem = Path(n).stem
            for c_idx in range(augment_copies):
                aug_img = apply_cctv_augmentation(src_img, rng)
                aug_name = f"{stem}_aug{c_idx}.jpg"
                cv2.imwrite(str(aug_dir / aug_name), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                train_items.append((f"aug_crops/{aug_name}", t))
                aug_count += 1

    rng.shuffle(train_items)

    o_path.mkdir(parents=True, exist_ok=True)
    (o_path / "train.txt").write_text("\n".join(f"{p}\t{t}" for p, t in train_items) + "\n", encoding="utf-8")
    (o_path / "val.txt").write_text("\n".join(f"{p}\t{t}" for p, t in val_items) + "\n", encoding="utf-8")
    (o_path / "dict.txt").write_text("\n".join(DICT_CHARS) + "\n", encoding="utf-8")

    stats = {
        "labeled_crops": len(rows),
        "unique_plates": len(plates),
        "train_crops": len(train_items),
        "val_crops": len(val_items),
        "augmented_crops": aug_count,
        "skipped": skipped,
        "invalid_format": invalid_format,
        "missing_images": missing,
    }
    print("Prepared Indian OCR dataset:", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Indian plate dataset for PaddleOCR")
    parser.add_argument("--data-dir", required=True, help="Directory containing crops/ and labels.txt")
    parser.add_argument("--out-dir", default="datasets/indian_ocr/prepared", help="Output directory")
    parser.add_argument("--val-frac", type=float, default=0.12)
    parser.add_argument("--max-per-plate", type=int, default=50)
    parser.add_argument("--augment", type=int, default=2, help="Synthetic CCTV blur copies per train crop")
    parser.add_argument("--strict-indian", action="store_true", help="Drop labels failing Indian plate regex")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dataset(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        val_frac=args.val_frac,
        max_per_plate=args.max_per_plate,
        seed=args.seed,
        augment_copies=args.augment,
        require_valid_indian=args.strict_indian,
    )


if __name__ == "__main__":
    main()
