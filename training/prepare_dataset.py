"""Prepare Indian Number Plate Dataset for PaddleOCR PP-OCRv5 Mobile Fine-Tuning.

Key guarantees:
  - Splits train/val/test by BOTH unique plate AND video (connected components),
    so NO plate AND NO video ever overlaps across splits.
  - Freezes the test split into a committed JSON file of SHA-256 hashes (no images).
  - Applies CCTV augmentation STRICTLY to training data (never val or test).
  - Prints counts by camera, plate type, line count, and character, warning on rare chars.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.indian_plates import clean_plate_text, validate_and_correct_indian_plate

DICT_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def apply_cctv_augmentation(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic blurry CCTV degradations (TRAINING ONLY)."""
    out = img.copy()

    if rng.random() < 0.55:
        k = rng.choice([3, 5, 7])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.7:
            kernel[k // 2, :] = 1.0 / k
        else:
            np.fill_diagonal(kernel, 1.0 / k)
        out = cv2.filter2D(out, -1, kernel)

    if rng.random() < 0.50:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(0.6, 1.6))

    if rng.random() < 0.50:
        h, w = out.shape[:2]
        scale = rng.uniform(0.38, 0.70)
        small = cv2.resize(out, (max(12, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.65:
        alpha = rng.uniform(0.70, 1.35)
        beta = rng.uniform(-25, 25)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if rng.random() < 0.60:
        q = rng.randint(28, 70)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return out


def split_by_plate_and_video(
    rows: list[dict[str, str]],
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    frozen_test_hashes: set[str] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Partition rows into (train, val, test) with ZERO plate overlap AND ZERO video overlap.

    Uses union-find connected components over (plate_text, video) pairs so if plate P
    appears in videos V1 and V2, both videos and all plates in them stay in the same split.
    """
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(x: tuple[str, str]) -> tuple[str, str]:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for r in rows:
        p_node = ("plate", r["label"])
        v_node = ("video", r["video"])
        union(p_node, v_node)

    comps: dict[tuple[str, str], list[dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        comps[find(("plate", r["label"]))].append(r)

    test_rows: list[dict[str, str]] = []
    remaining_comps: list[list[dict[str, str]]] = []
    frozen = frozen_test_hashes or set()

    for comp_rows in comps.values():
        if frozen and any(_sha256(r["filename"]) in frozen for r in comp_rows):
            test_rows.extend(comp_rows)
        else:
            remaining_comps.append(comp_rows)

    rng = random.Random(seed)
    rng.shuffle(remaining_comps)

    total_n = len(rows)
    target_test = round(total_n * test_frac)
    target_val = round(total_n * val_frac)

    val_rows: list[dict[str, str]] = []
    train_rows: list[dict[str, str]] = []

    for comp_rows in remaining_comps:
        if len(test_rows) < target_test and not frozen:
            test_rows.extend(comp_rows)
        elif len(val_rows) < target_val:
            val_rows.extend(comp_rows)
        else:
            train_rows.extend(comp_rows)

    return train_rows, val_rows, test_rows


def freeze_test_hashes(test_rows: list[dict[str, str]], out_json: str | Path) -> Path:
    """Save SHA-256 hashes of the test set (zero images or raw plate text)."""
    payload = {
        "schema": "numbernetra-frozen-test-hashes-v1",
        "count": len(test_rows),
        "filename_sha256": sorted({_sha256(r["filename"]) for r in test_rows}),
        "plate_sha256": sorted({_sha256(r["label"]) for r in test_rows}),
        "video_sha256": sorted({_sha256(r["video"]) for r in test_rows}),
    }
    p = Path(out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def compute_dataset_stats(
    rows: list[dict[str, str]],
    rare_threshold: int = 15,
) -> dict[str, Any]:
    """Compute counts by camera, plate type, line count, and character + rare-char warnings."""
    by_camera = collections.Counter(r.get("camera", "unknown") for r in rows)
    by_plate_type = collections.Counter(r.get("plate_category", "UNKNOWN") for r in rows)
    by_line_count = collections.Counter(r.get("one_or_two_line", "unknown") for r in rows)
    by_char = collections.Counter(ch for r in rows for ch in r["label"])
    rare_chars = sorted(ch for ch in DICT_CHARS if by_char.get(ch, 0) < rare_threshold)
    return {
        "total": len(rows),
        "by_camera": dict(sorted(by_camera.items())),
        "by_plate_type": dict(sorted(by_plate_type.items())),
        "by_line_count": dict(sorted(by_line_count.items())),
        "by_char": dict(sorted(by_char.items())),
        "rare_chars": rare_chars,
        "rare_threshold": rare_threshold,
    }


def print_dataset_stats(stats: dict[str, Any]) -> None:
    print(f"Total labeled crops: {stats['total']}")
    print(f"  By camera     : {stats['by_camera']}")
    print(f"  By plate type : {stats['by_plate_type']}")
    print(f"  By line count : {stats['by_line_count']}")
    print("  By character  : " + " ".join(f"{k}:{v}" for k, v in stats["by_char"].items()))
    if stats["rare_chars"]:
        print(
            f"  WARNING — Rare chars (<{stats['rare_threshold']} occurrences): {stats['rare_chars']}"
        )


def _load_label_rows(labels_csv: Path, crops_dir: Path, require_valid_indian: bool) -> tuple[list[dict[str, str]], int, int]:
    rows: list[dict[str, str]] = []
    skipped = 0
    missing = 0
    with open(labels_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            raw = (r.get("label") or "").strip()
            if not raw or raw.lower() in ("unreadable", "-"):
                skipped += 1
                continue
            cleaned = clean_plate_text(raw)
            if not cleaned:
                skipped += 1
                continue
            val = validate_and_correct_indian_plate(cleaned)
            if require_valid_indian and not val.is_valid:
                skipped += 1
                continue
            fname = r["filename"].strip()
            if not (crops_dir / fname).exists():
                missing += 1
                continue
            row = dict(r)
            row["label"] = val.normalized if val.is_valid else cleaned
            row["video"] = r.get("video", "unknown")
            row["camera"] = r.get("camera", "unknown")
            row["plate_category"] = r.get("plate_category", "PRIVATE")
            row["one_or_two_line"] = r.get("one_or_two_line", "one")
            rows.append(row)
    return rows, skipped, missing


def prepare_dataset(
    data_dir: str,
    out_dir: str,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    max_per_plate: int = 50,
    seed: int = 42,
    augment_copies: int = 0,
    frozen_test_path: str = "training/frozen_test_hashes.json",
    require_valid_indian: bool = False,
) -> dict[str, Any]:
    d_path = Path(data_dir)
    o_path = Path(out_dir)
    crops_dir = d_path / "crops"
    labels_csv = d_path / "labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(f"labels.csv not found at {labels_csv}")

    rows, skipped, missing = _load_label_rows(labels_csv, crops_dir, require_valid_indian)
    stats = compute_dataset_stats(rows)
    print_dataset_stats(stats)

    frozen_path = Path(frozen_test_path)
    frozen_hashes: set[str] | None = None
    if frozen_path.exists():
        frozen_data = json.loads(frozen_path.read_text(encoding="utf-8"))
        frozen_hashes = set(frozen_data.get("filename_sha256", []))

    train_all, val_rows, test_rows = split_by_plate_and_video(
        rows,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        frozen_test_hashes=frozen_hashes,
    )

    if not frozen_path.exists() and test_rows:
        freeze_test_hashes(test_rows, frozen_path)
        print(f"Froze test split hashes -> {frozen_path}")

    rng = random.Random(seed)
    by_plate: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in train_all:
        by_plate[r["label"]].append(r)

    train_selected: list[dict[str, str]] = []
    for lst in by_plate.values():
        rng.shuffle(lst)
        train_selected.extend(lst[:max_per_plate] if max_per_plate else lst)

    train_items: list[tuple[str, str]] = [(f"crops/{r['filename']}", r["label"]) for r in train_selected]
    val_items: list[tuple[str, str]] = [(f"crops/{r['filename']}", r["label"]) for r in val_rows]
    test_items: list[tuple[str, str]] = [(f"crops/{r['filename']}", r["label"]) for r in test_rows]

    # Augmentation strictly on TRAIN ONLY (never val or test)
    aug_count = 0
    if augment_copies > 0:
        aug_dir = o_path / "aug_crops"
        aug_dir.mkdir(parents=True, exist_ok=True)
        for r in train_selected:
            src_img = cv2.imread(str(crops_dir / r["filename"]))
            if src_img is None:
                continue
            stem = Path(r["filename"]).stem
            for c_idx in range(augment_copies):
                aug_img = apply_cctv_augmentation(src_img, rng)
                aug_name = f"{stem}_aug{c_idx}.jpg"
                cv2.imwrite(str(aug_dir / aug_name), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                train_items.append((f"aug_crops/{aug_name}", r["label"]))
                aug_count += 1

    rng.shuffle(train_items)
    o_path.mkdir(parents=True, exist_ok=True)
    (o_path / "train.txt").write_text("\n".join(f"{p}\t{t}" for p, t in train_items) + "\n", encoding="utf-8")
    (o_path / "val.txt").write_text("\n".join(f"{p}\t{t}" for p, t in val_items) + "\n", encoding="utf-8")
    (o_path / "test.txt").write_text("\n".join(f"{p}\t{t}" for p, t in test_items) + "\n", encoding="utf-8")
    (o_path / "dict.txt").write_text("\n".join(DICT_CHARS) + "\n", encoding="utf-8")

    return {
        "train_crops": len(train_items),
        "val_crops": len(val_items),
        "test_crops": len(test_items),
        "augmented_crops": aug_count,
        "skipped": skipped,
        "missing_images": missing,
        "stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free Indian plate dataset")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default="datasets/indian_ocr/prepared")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--max-per-plate", type=int, default=50)
    parser.add_argument("--augment", type=int, default=2, help="Train-only CCTV blur copies per crop")
    parser.add_argument("--frozen-test", default="training/frozen_test_hashes.json")
    parser.add_argument("--strict-indian", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dataset(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        max_per_plate=args.max_per_plate,
        seed=args.seed,
        augment_copies=args.augment,
        frozen_test_path=args.frozen_test,
        require_valid_indian=args.strict_indian,
    )


if __name__ == "__main__":
    main()
