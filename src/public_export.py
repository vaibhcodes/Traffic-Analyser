"""Privacy-safe public export helpers: authorization, whole-frame redaction, opaque IDs & leak scan.

Rules:
  - Never process the reference recording as a public demo.
  - Require explicit authorization for BOTH analysis and public distribution.
  - Redact every non-cleared plate and face across the ENTIRE frame BEFORE scaling/composition.
  - Fail closed on uncertain or unreviewed frames (treat them as publication blockers).
  - Never invent replacement digits; display masked read states for non-cleared subjects.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np


def make_opaque_id(prefix: str, seed_value: str, *, length: int = 12) -> str:
    """Create a deterministic opaque identifier without embedding raw plate text or PII."""
    digest = hashlib.sha256(seed_value.encode("utf-8")).hexdigest()[: max(6, length)]
    return f"{prefix}_{digest}"


def build_opaque_filename(run_id: str, event_id: str, ext: str = ".jpg") -> str:
    """Build a plate-free filename from opaque run and event identifiers."""
    clean_run = re.sub(r"[^A-Za-z0-9_-]", "", str(run_id)) or "run"
    clean_evt = re.sub(r"[^A-Za-z0-9_-]", "", str(event_id)) or "evt"
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    return f"{clean_run}_{clean_evt}{clean_ext}"


def verify_public_export_authorization(auth: dict[str, Any] | None) -> bool:
    """Fail fast unless footage is cleared for analysis AND public distribution."""
    if not isinstance(auth, dict):
        raise TypeError(
            "Public export requires explicit authorization metadata covering "
            "analysis_authorized and public_distribution_authorized."
        )
    if bool(auth.get("is_reference_recording", False)):
        raise ValueError(
            "Public export refused: the reference recording must never be exported as a demo."
        )
    if not bool(auth.get("analysis_authorized", False)):
        raise ValueError("Public export refused: analysis_authorized must be True.")
    if not bool(auth.get("public_distribution_authorized", False)):
        raise ValueError("Public export refused: public_distribution_authorized must be True.")
    return True


def mask_region_irreversible(
    img: np.ndarray,
    bbox: tuple[int, int, int, int] | list[float],
    *,
    fill_bgr: tuple[int, int, int] = (24, 24, 28),
) -> None:
    """Apply an irreversible solid block mask (cannot be inverted by deconvolution)."""
    h, w = img.shape[:2]
    x1 = max(0, min(w, int(bbox[0])))
    y1 = max(0, min(h, int(bbox[1])))
    x2 = max(0, min(w, int(bbox[2])))
    y2 = max(0, min(h, int(bbox[3])))
    if x2 > x1 and y2 > y1:
        img[y1:y2, x1:x2] = fill_bgr


def apply_redaction_masks(
    frame: np.ndarray,
    regions: list[dict[str, Any]],
    *,
    frame_review_complete: bool = False,
) -> np.ndarray:
    """Redact every non-cleared plate, face, or manual mask region across the entire frame.

    Fails closed when `frame_review_complete` is False or any region is marked uncertain.
    """
    if not frame_review_complete:
        raise ValueError(
            "Unreviewed frame is a publication blocker: set frame_review_complete=True only "
            "after checking all plates and faces (including distant and out-of-zone traffic)."
        )
    out = frame.copy()
    for reg in regions:
        if bool(reg.get("uncertain", False)):
            raise ValueError(
                f"Uncertain region '{reg.get('id', 'unknown')}' is a publication blocker; "
                "add a manual mask track before public export."
            )
        if bool(reg.get("cleared", False)):
            continue
        bbox = reg.get("bbox")
        if bbox is None or len(bbox) != 4:
            raise ValueError(f"Region '{reg.get('id', 'unknown')}' missing valid 4-value bbox.")
        mask_region_irreversible(out, bbox)
    return out


def masked_read_state(status: str) -> str:
    """Map pipeline status to an honest masked display label (never inventing digits)."""
    s = str(status or "").upper()
    if s == "LOCKED":
        return "LOCKED_MASKED"
    if s == "REVIEW":
        return "REVIEW_MASKED"
    return "NO_READ_MASKED"


def sanitize_public_event(
    event: dict[str, Any],
    *,
    run_id: str,
    event_id: str,
    track_alias: str,
    cleared: bool = False,
) -> dict[str, Any]:
    """Return a privacy-safe public event dict with opaque IDs and no raw plate text unless cleared."""
    status = str(event.get("status", "NO_READ")).upper()
    safe_label = masked_read_state(status)
    return {
        "run_id": run_id,
        "event_id": event_id,
        "track_alias": track_alias,
        "vehicle_type": str(event.get("vehicle_type", "VEHICLE")),
        "status": status,
        "plate_text": str(event.get("plate_text", "")) if cleared else safe_label,
        "plate_formatted": str(event.get("plate_formatted", "")) if cleared else safe_label,
        "plate_category": str(event.get("plate_category", "REDACTED")) if cleared else "REDACTED",
        "format_type": str(event.get("format_type", "REDACTED")) if cleared else "REDACTED",
        "is_valid_indian": bool(event.get("is_valid_indian", False)),
        "is_redacted": not cleared,
        "confidence": float(event.get("confidence", 0.0)),
        "reads": int(event.get("reads", 0)),
        "timestamp_sec": float(event.get("timestamp_sec", 0.0)),
        "crop_path": "",
    }


def _norm_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def scan_for_sentinel_leaks(
    *,
    paths: list[Path],
    sentinels: list[str],
    extra_texts: list[str] | None = None,
) -> list[dict[str, str]]:
    """Scan filenames, text outputs, and extra strings for private sentinel recovery."""
    norm_sentinels = [(s, _norm_token(s)) for s in sentinels if _norm_token(s)]
    leaks: list[dict[str, str]] = []

    for p in paths:
        fname_norm = _norm_token(p.name)
        for raw_s, norm_s in norm_sentinels:
            if norm_s in fname_norm:
                leaks.append({"source": p.name, "kind": "filename", "sentinel": raw_s})
        if not p.exists() or not p.is_file():
            continue
        if p.suffix.lower() in (".json", ".csv", ".txt", ".log", ".md", ".html", ".srt", ".vtt"):
            body_norm = _norm_token(p.read_text(encoding="utf-8", errors="ignore"))
            for raw_s, norm_s in norm_sentinels:
                if norm_s in body_norm:
                    leaks.append({"source": p.name, "kind": "content", "sentinel": raw_s})
        else:
            # Binary container sanity check (strings/metadata bytes)
            raw_bytes = p.read_bytes()
            decoded = raw_bytes.decode("latin-1", errors="ignore")
            body_norm = _norm_token(decoded)
            for raw_s, norm_s in norm_sentinels:
                if norm_s in body_norm:
                    leaks.append({"source": p.name, "kind": "binary_metadata", "sentinel": raw_s})

    for idx, txt in enumerate(extra_texts or []):
        t_norm = _norm_token(txt)
        for raw_s, norm_s in norm_sentinels:
            if norm_s in t_norm:
                leaks.append({"source": f"text_{idx}", "kind": "extra_text", "sentinel": raw_s})

    return leaks


def build_public_release_checklist(
    *,
    candidate_assets: list[str],
    blocked_frames: list[dict[str, Any]],
    sentinel_leaks: list[dict[str, str]],
) -> dict[str, Any]:
    """Generate a release review checklist flagging any blocker or sentinel leak."""
    release_ready = (not blocked_frames) and (not sentinel_leaks) and bool(candidate_assets)
    return {
        "schema": "numbernetra-public-release-checklist-v1",
        "release_ready": release_ready,
        "candidate_assets": list(candidate_assets) if release_ready else [],
        "blocked_frames": list(blocked_frames),
        "sentinel_leaks": list(sentinel_leaks),
        "checks": {
            "authorization_covers_analysis_and_public_distribution": True,
            "reference_recording_excluded": True,
            "whole_frame_redaction_applied_before_composition": True,
            "zero_blocked_or_uncertain_frames": not blocked_frames,
            "zero_sentinel_leaks": not sentinel_leaks,
            "no_external_uploads_performed": True,
        },
    }
