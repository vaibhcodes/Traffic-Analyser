"""TDD tests for leak-free union-find splits, duplicate/tamper detection & slice reporting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from training.prepare_dataset import (
    audit_split_leakage,
    compute_rich_slice_counts,
    freeze_private_manifest,
    split_by_plate_and_video,
    verify_frozen_manifest,
)


def _row(
    fn: str,
    video: str,
    label: str | None,
    *,
    session_id: str | None = None,
    camera: str = "cam_01",
    track_id: int = 1,
    dhash: str = "",
    demo_authorized: bool = False,
) -> dict:
    return {
        "filename": fn,
        "video": video,
        "session_id": session_id or video,
        "camera": camera,
        "track_id": str(track_id),
        "label": label,
        "dhash": dhash,
        "demo_authorized": "true" if demo_authorized else "false",
    }


def test_bridge_components_and_plate_in_two_videos_stay_together() -> None:
    rows = [
        _row("a.jpg", "v1", "MH12DE1433", session_id="s1"),
        _row("b.jpg", "v2", "MH12DE1433", session_id="s2"),  # bridges v1 and v2
        _row("c.jpg", "v2", "DL3CAB1234", session_id="s2"),
        _row("d.jpg", "v3", "DL3CAB1234", session_id="s3"),  # bridges v2 and v3
        _row("e.jpg", "v4", "KA03MG2345", session_id="s4"),
        _row("f.jpg", "v5", "GJ01AB5678", session_id="s5"),
        _row("g.jpg", "v6", "TN09BZ0001", session_id="s6"),
    ]
    tr, va, te = split_by_plate_and_video(rows, val_frac=0.2, test_frac=0.2, seed=42, require_nonempty=True)
    # All bridged videos v1, v2, v3 MUST land in the exact same split
    for sp in (tr, va, te):
        vids = {r["video"] for r in sp}
        if vids & {"v1", "v2", "v3"}:
            assert {"v1", "v2", "v3"}.issubset(vids)
    audit = audit_split_leakage(tr, va, te)
    assert audit["has_leakage"] is False


def test_repeated_local_track_ids_and_unknown_plates_do_not_merge() -> None:
    # Different videos sharing track_id=1 AND unreadable plates must stay independent!
    rows = [
        _row("u1.jpg", "v1", "unreadable", track_id=1),
        _row("u2.jpg", "v2", None, track_id=1),
        _row("u3.jpg", "v3", "unreadable", track_id=1),
        _row("p1.jpg", "v4", "MH12DE1433", track_id=1),
        _row("p2.jpg", "v5", "DL3CAB1234", track_id=1),
        _row("p3.jpg", "v6", "KA03MG2345", track_id=1),
    ]
    tr, va, te = split_by_plate_and_video(rows, val_frac=0.2, test_frac=0.2, seed=7, require_nonempty=True)
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert audit_split_leakage(tr, va, te)["has_leakage"] is False


def test_single_giant_connected_component_fails_clearly() -> None:
    rows = [
        _row("a.jpg", "v1", "MH12DE1433", session_id="s1"),
        _row("b.jpg", "v2", "MH12DE1433", session_id="s2"),
        _row("c.jpg", "v2", "DL3CAB1234", session_id="s2"),
        _row("d.jpg", "v3", "DL3CAB1234", session_id="s3"),
    ]
    with pytest.raises(ValueError, match="independent recordings"):
        split_by_plate_and_video(rows, val_frac=0.2, test_frac=0.2, seed=42, require_nonempty=True)


def test_demo_clip_excluded_from_val_and_test() -> None:
    rows = [
        _row("demo.jpg", "v_demo", "MH12DE1433", demo_authorized=True),
        _row("r1.jpg", "v1", "DL3CAB1234"),
        _row("r2.jpg", "v2", "KA03MG2345"),
        _row("r3.jpg", "v3", "GJ01AB5678"),
        _row("r4.jpg", "v4", "TN09BZ0001"),
    ]
    _tr, va, te = split_by_plate_and_video(rows, val_frac=0.25, test_frac=0.25, seed=42, require_nonempty=True)
    assert "v_demo" not in {r["video"] for r in va}
    assert "v_demo" not in {r["video"] for r in te}


def test_aggregate_frozen_manifest_hides_individual_hashes_and_detects_tampering(tmp_path: Path) -> None:
    test_rows = [
        _row("t1.jpg", "v_t1", "MH12DE1433", camera="cam_a"),
        _row("t2.jpg", "v_t2", "DL3CAB1234", camera="cam_b"),
    ]
    priv_path = tmp_path / "private_test.json"
    pub_path = tmp_path / "public_provenance.json"
    freeze_private_manifest(
        train_count=10,
        val_count=3,
        test_rows=test_rows,
        private_out=priv_path,
        public_out=pub_path,
    )
    pub_raw = pub_path.read_text(encoding="utf-8")
    pub_data = json.loads(pub_raw)
    # Public provenance must contain ONLY aggregate digest & counts — NO raw plates, NO paths, NO individual plate SHA256!
    assert "MH12DE1433" not in pub_raw
    assert "t1.jpg" not in pub_raw
    assert hashlib.sha256(b"MH12DE1433").hexdigest() not in pub_raw
    assert pub_data["split_counts"] == {"train": 10, "val": 3, "test": 2}
    assert len(pub_data["manifest_sha256"]) == 64

    # Verification passes on identical rows
    assert verify_frozen_manifest(priv_path, test_rows, pub_path) is True

    # Appending a new test example MUST fail loudly
    tampered = test_rows + [_row("t3.jpg", "v_t3", "KA03MG2345")]
    with pytest.raises(ValueError, match="frozen manifest"):
        verify_frozen_manifest(priv_path, tampered, pub_path)


def test_cross_split_duplicate_leakage_and_missing_slices() -> None:
    tr = [_row("a.jpg", "v1", "MH12DE1433", dhash="0123456789abcdef")]
    va = [_row("b.jpg", "v2", "DL3CAB1234", dhash="0123456789abcdef")]  # duplicate dhash across splits!
    te = [_row("c.jpg", "v3", "KA03MG2345")]
    audit = audit_split_leakage(tr, va, te)
    assert audit["has_leakage"] is True
    assert audit["duplicate_hash_overlap"] == 1

    counts = compute_rich_slice_counts(tr)
    assert counts["by_camera"] == {"cam_01": 1}
    assert counts["by_layout"] == "missing"
    assert counts["by_vehicle_type"] == "missing"
    assert counts["by_day_or_night"] == "missing"
