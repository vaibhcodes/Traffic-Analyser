"""Prepare Indian Number Plate Dataset for PaddleOCR PP-OCRv5 Mobile Fine-Tuning.

Guarantees:
  - Union-find connected-component split grouping by normalized plate identity,
    source video, AND source session (zero overlap across splits).
  - Unreadable / unknown plates are kept isolated (NEVER merged into one global vehicle).
  - Repeated local track IDs across videos never link unrelated vehicles.
  - Fails clearly if a valid 3-way split is impossible (e.g., giant connected component).
  - Public demonstration clips (`demo_authorized=true`) are never placed in val or test.
  - Public frozen provenance stores ONLY an aggregate manifest SHA-256 digest and split
    counts (NO raw IDs, NO paths, NO individual plate hashes).
  - Reruns verify against the frozen manifest so test examples cannot be silently appended.
  - CCTV augmentation is applied strictly to training data only.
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
UNREADABLE_TOKENS = frozenset({"", "-", "unreadable", "unknown", "none", "null"})


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_identity(label: str | None) -> str | None:
    """Return normalized plate identity or None if unreadable/unknown."""
    if label is None:
        return None
    raw = str(label).strip()
    if raw.lower() in UNREADABLE_TOKENS:
        return None
    cleaned = clean_plate_text(raw)
    if not cleaned:
        return None
    val = validate_and_correct_indian_plate(cleaned)
    return val.normalized if val.is_valid else cleaned


def _canonical_test_digest(test_rows: list[dict[str, Any]]) -> str:
    """Aggregate SHA-256 digest over canonical sorted test-row fingerprints."""
    entries = sorted(
        f"{r.get('video', '')}|{r.get('session_id', r.get('video', ''))}|{r.get('filename', '')}|{_normalize_identity(r.get('label')) or 'UNKNOWN'}"
        for r in test_rows
    )
    payload = "\n".join(entries).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_demo_row(row: dict[str, Any]) -> bool:
    val = str(row.get("demo_authorized", "false")).strip().lower()
    return val in ("true", "yes", "1") or str(row.get("split", "")).strip().lower() == "demo"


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
    rows: list[dict[str, Any]],
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    frozen_test_hashes: set[str] | None = None,
    require_nonempty: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition rows into (train, val, test) grouped by plate, video, and session."""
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

    for idx, r in enumerate(rows):
        norm_plate = _normalize_identity(r.get("label"))
        v_node = ("video", str(r.get("video", f"vid_unknown_{idx}")))
        s_node = ("session", str(r.get("session_id") or r.get("video", f"sess_unknown_{idx}")))
        union(v_node, s_node)
        if norm_plate is not None:
            union(v_node, ("plate", norm_plate))
        else:
            # Keep every unreadable/unknown row distinct (never merge into one global vehicle)
            union(v_node, ("unknown", f"{r.get('video', '')}:{r.get('filename', idx)}"))

    comps: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        v_node = ("video", str(r.get("video", f"vid_unknown_{idx}")))
        comps[find(v_node)].append(r)

    if require_nonempty and len(comps) < 3:
        raise ValueError(
            f"Cannot build non-empty train/val/test splits from only {len(comps)} connected "
            "component(s). Collect additional independent recordings instead of splitting "
            "adjacent frames or bridged sessions."
        )

    test_rows: list[dict[str, Any]] = []
    demo_train_only: list[list[dict[str, Any]]] = []
    remaining_comps: list[list[dict[str, Any]]] = []
    frozen = frozen_test_hashes or set()

    for comp_rows in comps.values():
        if any(_is_demo_row(r) for r in comp_rows):
            demo_train_only.append(comp_rows)
        elif frozen and any(_sha256(str(r["filename"])) in frozen for r in comp_rows):
            test_rows.extend(comp_rows)
        else:
            remaining_comps.append(comp_rows)

    rng = random.Random(seed)
    rng.shuffle(remaining_comps)

    total_n = len(rows)
    target_test = max(1, round(total_n * test_frac)) if require_nonempty else round(total_n * test_frac)
    target_val = max(1, round(total_n * val_frac)) if require_nonempty else round(total_n * val_frac)

    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []

    for comp_rows in demo_train_only:
        train_rows.extend(comp_rows)

    for comp_rows in remaining_comps:
        if len(test_rows) < target_test and not frozen:
            test_rows.extend(comp_rows)
        elif len(val_rows) < target_val:
            val_rows.extend(comp_rows)
        else:
            train_rows.extend(comp_rows)

    if require_nonempty and (not train_rows or not val_rows or not test_rows):
        raise ValueError(
            f"Invalid split sizes (train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}). "
            "Collect additional independent recordings instead of reusing bridged components."
        )

    return train_rows, val_rows, test_rows


def freeze_private_manifest(
    *,
    train_count: int,
    val_count: int,
    test_rows: list[dict[str, Any]],
    private_out: str | Path,
    public_out: str | Path,
) -> tuple[Path, Path]:
    """Write full private test manifest locally and aggregate digest-only public provenance."""
    digest = _canonical_test_digest(test_rows)
    priv_p = Path(private_out)
    priv_p.parent.mkdir(parents=True, exist_ok=True)
    priv_payload = {
        "schema": "numbernetra-private-frozen-test-v1",
        "manifest_sha256": digest,
        "test_filenames": sorted(str(r["filename"]) for r in test_rows),
        "count": len(test_rows),
    }
    priv_p.write_text(json.dumps(priv_payload, indent=2), encoding="utf-8")

    pub_p = Path(public_out)
    pub_p.parent.mkdir(parents=True, exist_ok=True)
    pub_payload = {
        "schema": "numbernetra-frozen-split-provenance-v1",
        "manifest_sha256": digest,
        "split_counts": {
            "train": int(train_count),
            "val": int(val_count),
            "test": len(test_rows),
        },
    }
    pub_p.write_text(json.dumps(pub_payload, indent=2), encoding="utf-8")
    return priv_p, pub_p


def verify_frozen_manifest(
    private_manifest_path: str | Path,
    current_test_rows: list[dict[str, Any]],
    public_provenance_path: str | Path | None = None,
) -> bool:
    """Verify current test rows match the frozen manifest digest (blocks silent appends)."""
    priv = json.loads(Path(private_manifest_path).read_text(encoding="utf-8"))
    cur_digest = _canonical_test_digest(current_test_rows)
    cur_files = sorted(str(r["filename"]) for r in current_test_rows)

    if cur_digest != priv.get("manifest_sha256") or cur_files != priv.get("test_filenames"):
        raise ValueError(
            "Current test split differs from frozen manifest! "
            "Refusing to overwrite or silently append test examples."
        )

    if public_provenance_path is not None:
        pub = json.loads(Path(public_provenance_path).read_text(encoding="utf-8"))
        if cur_digest != pub.get("manifest_sha256"):
            raise ValueError(
                "Current test split digest does not match public frozen manifest provenance!"
            )
    return True


def audit_split_leakage(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check actual split rows for plate, video, session, and duplicate-hash overlap."""
    splits = {"train": train_rows, "val": val_rows, "test": test_rows}
    names = ("train", "val", "test")

    plate_overlap = 0
    video_overlap = 0
    session_overlap = 0
    dup_hash_overlap = 0

    for i in range(3):
        for j in range(i + 1, 3):
            a, b = splits[names[i]], splits[names[j]]
            pa = {p for r in a if (p := _normalize_identity(r.get("label"))) is not None}
            pb = {p for r in b if (p := _normalize_identity(r.get("label"))) is not None}
            plate_overlap += len(pa & pb)

            va = {str(r.get("video", "")) for r in a if r.get("video")}
            vb = {str(r.get("video", "")) for r in b if r.get("video")}
            video_overlap += len(va & vb)

            sa = {str(r.get("session_id", "")) for r in a if r.get("session_id")}
            sb = {str(r.get("session_id", "")) for r in b if r.get("session_id")}
            session_overlap += len(sa & sb)

            ha = {str(r.get("dhash", "")) for r in a if r.get("dhash")}
            hb = {str(r.get("dhash", "")) for r in b if r.get("dhash")}
            dup_hash_overlap += len(ha & hb)

    has_leakage = bool(plate_overlap or video_overlap or session_overlap or dup_hash_overlap)

    # Track repeated identities across distinct cameras (informational slice)
    plate_cams: dict[str, set[str]] = collections.defaultdict(set)
    for r in train_rows + val_rows + test_rows:
        norm = _normalize_identity(r.get("label"))
        cam = str(r.get("camera", "")).strip()
        if norm and cam:
            plate_cams[norm].add(cam)
    cross_camera_identities = sum(1 for cams in plate_cams.values() if len(cams) > 1)

    return {
        "has_leakage": has_leakage,
        "plate_overlap": plate_overlap,
        "video_overlap": video_overlap,
        "session_overlap": session_overlap,
        "duplicate_hash_overlap": dup_hash_overlap,
        "cross_camera_identities": cross_camera_identities,
    }


def freeze_test_hashes(test_rows: list[dict[str, str]], out_json: str | Path) -> Path:
    """Backwards-compatible aggregate digest writer (no raw plates or individual plate hashes)."""
    digest = _canonical_test_digest(test_rows)
    payload = {
        "schema": "numbernetra-frozen-split-provenance-v1",
        "count": len(test_rows),
        "manifest_sha256": digest,
    }
    p = Path(out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def _width_bucket(w: Any) -> str | None:
    if w in (None, ""):
        return None
    wf = float(w)
    if wf < 60:
        return "<60px"
    if wf < 100:
        return "60-99px"
    if wf < 150:
        return "100-149px"
    return ">=150px"


def compute_rich_slice_counts(rows: list[dict[str, Any]], rare_threshold: int = 15) -> dict[str, Any]:
    """Compute counts across slices; report unsupported slices explicitly as 'missing'."""
    def _count(key_fn) -> dict[str, int] | str:
        c: collections.Counter[str] = collections.Counter()
        for r in rows:
            val = key_fn(r)
            if val not in (None, ""):
                c[str(val)] += 1
        return dict(sorted(c.items())) if c else "missing"

    by_char: collections.Counter[str] = collections.Counter()
    for r in rows:
        norm = _normalize_identity(r.get("label"))
        if norm:
            by_char.update(norm)
    rare_chars = sorted(ch for ch in DICT_CHARS if by_char.get(ch, 0) < rare_threshold)

    return {
        "total": len(rows),
        "by_source": _count(lambda r: r.get("source") or r.get("video")),
        "by_camera": _count(lambda r: r.get("camera")),
        "by_layout": _count(lambda r: r.get("one_or_two_line") or r.get("plate_layout")),
        "by_vehicle_type": _count(lambda r: r.get("vehicle_type") or r.get("vehicle_class")),
        "by_width_bucket": _count(lambda r: _width_bucket(r.get("width") or r.get("plate_width_px"))),
        "by_readable_status": _count(
            lambda r: "unreadable" if _normalize_identity(r.get("label")) is None else "readable"
        ),
        "by_day_or_night": _count(lambda r: r.get("day_or_night") or r.get("lighting")),
        "by_char": dict(sorted(by_char.items())) if by_char else "missing",
        "rare_chars": rare_chars,
        "rare_threshold": rare_threshold,
    }


def compute_dataset_stats(
    rows: list[dict[str, str]],
    rare_threshold: int = 15,
) -> dict[str, Any]:
    """Compute counts by camera, plate type, line count, and character + rare-char warnings."""
    by_camera = collections.Counter(r.get("camera", "unknown") for r in rows)
    by_plate_type = collections.Counter(r.get("plate_category", "UNKNOWN") for r in rows)
    by_line_count = collections.Counter(r.get("one_or_two_line", "unknown") for r in rows)
    by_char = collections.Counter(ch for r in rows if r.get("label") for ch in r["label"])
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
            norm = _normalize_identity(raw)
            if norm is None:
                skipped += 1
                continue
            val = validate_and_correct_indian_plate(norm)
            if require_valid_indian and not val.is_valid:
                skipped += 1
                continue
            fname = r["filename"].strip()
            if not (crops_dir / fname).exists():
                missing += 1
                continue
            row = dict(r)
            row["label"] = val.normalized if val.is_valid else norm
            row["video"] = r.get("video", "unknown")
            row["session_id"] = r.get("session_id") or row["video"]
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
    private_frozen_path: str = "datasets/indian_ocr/private_frozen_test.json",
    public_provenance_path: str = "training/frozen_split_provenance.json",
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

    priv_path = Path(private_frozen_path)
    pub_path = Path(public_provenance_path)
    frozen_hashes: set[str] | None = None
    if priv_path.exists():
        priv_data = json.loads(priv_path.read_text(encoding="utf-8"))
        frozen_hashes = {_sha256(fn) for fn in priv_data.get("test_filenames", [])}

    train_all, val_rows, test_rows = split_by_plate_and_video(
        rows,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        frozen_test_hashes=frozen_hashes,
        require_nonempty=True,
    )

    leakage = audit_split_leakage(train_all, val_rows, test_rows)
    if leakage["has_leakage"]:
        raise ValueError(f"Leakage detected across splits: {leakage}")

    if priv_path.exists():
        verify_frozen_manifest(priv_path, test_rows, pub_path if pub_path.exists() else None)
    else:
        freeze_private_manifest(
            train_count=len(train_all),
            val_count=len(val_rows),
            test_rows=test_rows,
            private_out=priv_path,
            public_out=pub_path,
        )

    rng = random.Random(seed)
    by_plate: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in train_all:
        by_plate[str(r["label"])].append(r)

    train_selected: list[dict[str, Any]] = []
    for lst in by_plate.values():
        rng.shuffle(lst)
        train_selected.extend(lst[:max_per_plate] if max_per_plate else lst)

    train_items: list[tuple[str, str]] = [(f"crops/{r['filename']}", str(r["label"])) for r in train_selected]
    val_items: list[tuple[str, str]] = [(f"crops/{r['filename']}", str(r["label"])) for r in val_rows]
    test_items: list[tuple[str, str]] = [(f"crops/{r['filename']}", str(r["label"])) for r in test_rows]

    # Augmentation strictly on TRAIN ONLY (val and test pixels stay untouched)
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
                train_items.append((f"aug_crops/{aug_name}", str(r["label"])))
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
        "leakage": leakage,
        "stats": stats,
        "slice_counts": compute_rich_slice_counts(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free Indian plate dataset")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default="datasets/indian_ocr/prepared")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--max-per-plate", type=int, default=50)
    parser.add_argument("--augment", type=int, default=2, help="Train-only CCTV blur copies per crop")
    parser.add_argument("--private-frozen", default="datasets/indian_ocr/private_frozen_test.json")
    parser.add_argument("--public-provenance", default="training/frozen_split_provenance.json")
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
        private_frozen_path=args.private_frozen,
        public_provenance_path=args.public_provenance,
        require_valid_indian=args.strict_indian,
    )


if __name__ == "__main__":
    main()
