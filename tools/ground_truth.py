"""Detector-independent ground-truth schema, validator, legacy crosswalk & exporters.

Keys:
  - Frames: (video_id, frame_index) with explicit `frame_origin` and `source_timestamp_sec`.
  - Tracks: (video_id, vehicle_id) with [first_frame, last_frame].

Exports:
  - YOLO two-class plate labels (`0: plate_one_line`, `1: plate_two_line`), writing empty
    `.txt` files for negative/empty frames.
  - PaddleOCR label list (`crop_rel_path<TAB>normalized_text`), skipping unreadable plates.
  - Aggregated QA counts ONLY (never leaks raw plate text in QA reports).
"""

from __future__ import annotations

import collections
import csv
from pathlib import Path
from typing import Any

from src.detector import INDIAN_CLASS_NAME_MAP
from src.indian_plates import clean_plate_text

PLATE_LAYOUT_TO_ID: dict[str, int] = {
    "plate_one_line": 0,
    "plate_two_line": 1,
}

VALID_ORIGINS = frozenset({"0-indexed", "1-indexed"})
VALID_LIGHTING = frozenset({"day", "night", "dusk", "dawn", "unknown"})


def _validate_bbox(bbox: Any, orig_w: int, orig_h: int, label: str) -> None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"{label}: bbox must be [x1, y1, x2, y2].")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not (0.0 <= x1 < x2 <= orig_w and 0.0 <= y1 < y2 <= orig_h):
        raise ValueError(
            f"{label}: bbox {bbox} is out of bounds for image size ({orig_w}x{orig_h})."
        )


def validate_ground_truth(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate canonical ground-truth JSON document strictly (fail-fast)."""
    if not isinstance(doc, dict) or doc.get("schema") != "numbernetra-gt-v1":
        raise ValueError("Ground truth schema must be 'numbernetra-gt-v1'.")
    origin = doc.get("frame_origin")
    if origin not in VALID_ORIGINS:
        raise ValueError(f"frame_origin must be in {sorted(VALID_ORIGINS)} (got {origin!r}).")

    seen_frames: set[tuple[str, int]] = set()
    for fr in doc.get("frames", []):
        vid = str(fr["video_id"])
        fidx = int(fr["frame_index"])
        fkey = (vid, fidx)
        if fkey in seen_frames:
            raise ValueError(f"duplicate frame key detected: {fkey}")
        seen_frames.add(fkey)

        orig_w = int(fr["orig_width"])
        orig_h = int(fr["orig_height"])
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError(f"Frame {fkey}: invalid image dimensions ({orig_w}x{orig_h}).")
        if fr.get("lighting", "unknown") not in VALID_LIGHTING:
            raise ValueError(f"Frame {fkey}: invalid lighting '{fr.get('lighting')}'.")

        vehicle_ids_in_frame: set[str] = set()
        for v in fr.get("vehicles", []):
            v_id = str(v["vehicle_id"])
            if v_id in vehicle_ids_in_frame:
                raise ValueError(f"Frame {fkey}: duplicate vehicle_id '{v_id}'.")
            vehicle_ids_in_frame.add(v_id)
            cls_key = str(v.get("vehicle_class", "")).strip().lower()
            if cls_key not in INDIAN_CLASS_NAME_MAP:
                raise ValueError(f"Frame {fkey} vehicle {v_id}: unmapped class '{v.get('vehicle_class')}'.")
            _validate_bbox(v["bbox"], orig_w, orig_h, f"Frame {fkey} vehicle {v_id}")

        seen_plate_ids: set[str] = set()
        for p in fr.get("plates", []):
            p_id = str(p["plate_id"])
            if p_id in seen_plate_ids:
                raise ValueError(f"Frame {fkey}: duplicate plate_id '{p_id}'.")
            seen_plate_ids.add(p_id)
            _validate_bbox(p["bbox"], orig_w, orig_h, f"Frame {fkey} plate {p_id}")

            matched_vid = p.get("vehicle_id")
            if matched_vid is not None and str(matched_vid) not in vehicle_ids_in_frame:
                raise ValueError(
                    f"Frame {fkey} plate {p_id}: orphan plate referencing missing vehicle_id '{matched_vid}'."
                )

            if p.get("layout") not in PLATE_LAYOUT_TO_ID:
                raise ValueError(f"Frame {fkey} plate {p_id}: unmapped layout '{p.get('layout')}'.")

            if not bool(p.get("reviewed", False)):
                raise ValueError(f"Frame {fkey} plate {p_id}: unreviewed label (must confirm manually).")

            if bool(p.get("readable", False)):
                if not p.get("raw_text"):
                    raise ValueError(f"Frame {fkey} plate {p_id}: readable plate missing raw_text.")
            else:
                if p.get("raw_text") is not None:
                    raise ValueError(f"Frame {fkey} plate {p_id}: unreadable plate must set raw_text=null.")
                if not p.get("unreadable_reason"):
                    raise ValueError(f"Frame {fkey} plate {p_id}: unreadable plate missing unreadable_reason.")

    seen_tracks: set[tuple[str, str]] = set()
    for tr in doc.get("tracks", []):
        tkey = (str(tr["video_id"]), str(tr["vehicle_id"]))
        if tkey in seen_tracks:
            raise ValueError(f"duplicate track key detected: {tkey}")
        seen_tracks.add(tkey)
        first_f = int(tr["first_frame"])
        last_f = int(tr["last_frame"])
        if last_f < first_f:
            raise ValueError(f"Track {tkey}: empty/inverted interval ({first_f}..{last_f}).")

    return doc


def crosswalk_legacy_csv(
    video_id: str,
    csv_path: str | Path,
    *,
    frame_origin: str = "0-indexed",
) -> dict[str, Any]:
    """Convert legacy per-video eval CSV into canonical track-level ground truth."""
    tracks: list[dict[str, Any]] = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            readable = str(row.get("readable", "no")).strip().lower() in ("yes", "true", "1")
            raw_txt = row.get("plate_text", "").strip()
            layout_raw = row.get("one_or_two_line", "one").strip().lower()
            layout = "plate_two_line" if layout_raw == "two" else "plate_one_line"
            tracks.append(
                {
                    "video_id": video_id,
                    "vehicle_id": str(row["vehicle_id"]).strip(),
                    "first_frame": int(row["first_frame"]),
                    "last_frame": int(row["last_frame"]),
                    "plate_width_px": float(row["plate_width_px"]) if row.get("plate_width_px") else None,
                    "layout": layout,
                    "lighting": row.get("day_or_night", "unknown").strip().lower(),
                    "readable": readable,
                    "raw_text": raw_txt if (readable and raw_txt) else None,
                    "normalized_text": clean_plate_text(raw_txt) if (readable and raw_txt) else None,
                    "unreadable_reason": None if readable else "legacy_marked_unreadable",
                    "reviewed": True,
                }
            )
    return {
        "schema": "numbernetra-gt-v1",
        "frame_origin": frame_origin,
        "frames": [],
        "tracks": tracks,
    }


def export_yolo_plate_labels(doc: dict[str, Any], out_dir: str | Path) -> int:
    """Export YOLO two-class plate label `.txt` files (including empty files for negative frames)."""
    validate_ground_truth(doc)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    written = 0

    for fr in doc.get("frames", []):
        vid = str(fr["video_id"])
        fidx = int(fr["frame_index"])
        ow = float(fr["orig_width"])
        oh = float(fr["orig_height"])
        lines: list[str] = []
        for p in fr.get("plates", []):
            cid = PLATE_LAYOUT_TO_ID[p["layout"]]
            x1, y1, x2, y2 = (float(v) for v in p["bbox"])
            cx = ((x1 + x2) / 2.0) / ow
            cy = ((y1 + y2) / 2.0) / oh
            bw = (x2 - x1) / ow
            bh = (y2 - y1) / oh
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        lbl_path = out_p / f"{vid}_f{fidx:06d}.txt"
        lbl_path.write_text("\n".join(lines), encoding="utf-8")
        written += 1
    return written


def export_paddleocr_labels(doc: dict[str, Any], out_txt: str | Path) -> int:
    """Export PaddleOCR recognition list for readable, reviewed plates only."""
    validate_ground_truth(doc)
    lines: list[str] = []
    for fr in doc.get("frames", []):
        vid = str(fr["video_id"])
        fidx = int(fr["frame_index"])
        for p in fr.get("plates", []):
            if not p.get("readable") or not p.get("normalized_text"):
                continue
            crop_rel = f"crops/{vid}_f{fidx:06d}_{p['plate_id']}.jpg"
            lines.append(f"{crop_rel}\t{p['normalized_text']}")
    out_p = Path(out_txt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def _pair_is_confusable(a: str, b: str, c1: str, c2: str) -> bool:
    if len(a) != len(b):
        return False
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    return bool(diffs) and all({x, y} == {c1, c2} for x, y in diffs)


def reconcile_double_check(
    primary: dict[tuple[str, str], str | None],
    secondary: dict[tuple[str, str], str | None],
) -> dict[str, int]:
    """Compare double-check annotations and return aggregated disagreement counts (no raw text)."""
    keys = sorted(set(primary) | set(secondary))
    agreements = disagreements = conf_0o = conf_1i = missing_pair = 0

    for k in keys:
        if k not in primary or k not in secondary:
            missing_pair += 1
            disagreements += 1
            continue
        p = clean_plate_text(primary[k] or "")
        s = clean_plate_text(secondary[k] or "")
        if p == s:
            agreements += 1
        else:
            disagreements += 1
            if _pair_is_confusable(p, s, "0", "O"):
                conf_0o += 1
            if _pair_is_confusable(p, s, "1", "I"):
                conf_1i += 1

    return {
        "total_checked": len(keys),
        "agreements": agreements,
        "disagreements": disagreements,
        "confusable_0_o": conf_0o,
        "confusable_1_i": conf_1i,
        "missing_pair": missing_pair,
    }


def compute_qa_summary(doc: dict[str, Any]) -> dict[str, Any]:
    """Return privacy-safe aggregated QA counts (never includes raw plate text or paths)."""
    frames = doc.get("frames", [])
    by_layout: collections.Counter[str] = collections.Counter()
    by_lighting: collections.Counter[str] = collections.Counter()
    empty_frames = vehicles = plates = readable = unreadable = 0

    for fr in frames:
        vs = fr.get("vehicles", [])
        ps = fr.get("plates", [])
        if not vs and not ps:
            empty_frames += 1
        vehicles += len(vs)
        plates += len(ps)
        by_lighting[str(fr.get("lighting", "unknown"))] += 1
        for p in ps:
            by_layout[str(p.get("layout", "unknown"))] += 1
            if p.get("readable"):
                readable += 1
            else:
                unreadable += 1

    return {
        "frames": len(frames),
        "empty_frames": empty_frames,
        "vehicles": vehicles,
        "plates": plates,
        "readable_plates": readable,
        "unreadable_plates": unreadable,
        "tracks": len(doc.get("tracks", [])),
        "by_layout": dict(sorted(by_layout.items())),
        "by_lighting": dict(sorted(by_lighting.items())),
    }
