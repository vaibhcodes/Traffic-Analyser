"""Unit tests for the Indian ANPR data pipeline."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from tools.extract_crops import compute_dhash, hamming_distance, select_varied_crops
from tools.label_crops import (
    confirm_label_input,
    export_label_studio_tasks,
    import_label_studio_annotations,
)
from training.prepare_dataset import (
    compute_dataset_stats,
    freeze_test_hashes,
    split_by_plate_and_video,
)
from training.synthetic_plates import generate_synthetic_plate, sample_indian_plate_text


def test_dhash_and_select_varied_crops_drops_near_duplicates() -> None:
    img_a = np.zeros((40, 120, 3), dtype=np.uint8)
    img_a[:, 60:] = 255  # left dark, right bright -> strong horizontal gradient
    img_a_near_dup = img_a.copy()
    img_a_near_dup[0:2, 0:2] = 128

    img_b = np.zeros((40, 120, 3), dtype=np.uint8)
    img_b[:, :60] = 255  # opposite horizontal gradient (left bright, right dark)

    ha, ha2, hb = compute_dhash(img_a), compute_dhash(img_a_near_dup), compute_dhash(img_b)
    assert hamming_distance(ha, ha2) <= 6
    assert hamming_distance(ha, hb) > 6

    cands = [
        {"frame": 1, "sharpness": 50.0, "dhash_int": ha},
        {"frame": 5, "sharpness": 90.0, "dhash_int": ha2},  # sharper near-dup wins
        {"frame": 10, "sharpness": 60.0, "dhash_int": hb},
    ]
    kept = select_varied_crops(cands, max_per_track=5, dedup_hamming=6)
    assert len(kept) == 2
    assert [k["frame"] for k in kept] == [5, 10]


def test_label_confirmation_and_label_studio_round_trip(tmp_path: Path) -> None:
    assert confirm_label_input("MH12DE1433", "") == ("MH12DE1433", True)
    assert confirm_label_input("MH120E1433", "MH12DE1433") == ("MH12DE1433", True)
    assert confirm_label_input("MH12DE1433", "unreadable") == ("unreadable", True)
    assert confirm_label_input("MH12DE1433", "-") == ("unreadable", True)
    assert confirm_label_input("", "") == ("", False)

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "filename,video,camera,track_id,frame,width,height,sharpness,dhash,plate_category,one_or_two_line\n"
        "c1.jpg,v1.mp4,cam1,1,10,120,30,100.0,0000,PRIVATE,one\n"
        "c2.jpg,v1.mp4,cam1,2,20,120,30,80.0,ffff,COMMERCIAL,two\n",
        encoding="utf-8",
    )
    guesses = tmp_path / "guesses.json"
    guesses.write_text(json.dumps({"c1.jpg": "MH12DE1433", "c2.jpg": "BAD"}), encoding="utf-8")

    tasks_json = tmp_path / "ls_tasks.json"
    export_label_studio_tasks(str(manifest), str(tasks_json), ocr_guesses_json=str(guesses))
    tasks = json.loads(tasks_json.read_text(encoding="utf-8"))
    assert len(tasks) == 2
    assert tasks[0]["predictions"][0]["result"][0]["value"]["text"] == ["MH12DE1433"]

    # Simulate human confirming c1 and marking c2 unreadable; drop any unannotated task
    tasks[0]["annotations"] = [
        {"result": [{"from_name": "plate_text", "value": {"text": ["MH12DE1433"]}}]}
    ]
    tasks[1]["annotations"] = [
        {"result": [{"from_name": "unreadable", "value": {"choices": ["unreadable"]}}]}
    ]
    annotated_json = tmp_path / "ls_annotated.json"
    annotated_json.write_text(json.dumps(tasks), encoding="utf-8")

    out_csv = tmp_path / "labels.csv"
    n = import_label_studio_annotations(str(annotated_json), str(out_csv))
    assert n == 2
    txt = out_csv.read_text(encoding="utf-8")
    assert "MH12DE1433" in txt
    assert "unreadable" in txt


def test_split_by_plate_and_video_has_zero_overlap_and_freezes_hashes(tmp_path: Path) -> None:
    rows = [
        {"filename": "a1.jpg", "video": "v1.mp4", "label": "MH12DE1433", "camera": "cam1", "plate_category": "PRIVATE", "one_or_two_line": "one"},
        {"filename": "a2.jpg", "video": "v2.mp4", "label": "MH12DE1433", "camera": "cam1", "plate_category": "PRIVATE", "one_or_two_line": "one"},
        {"filename": "b1.jpg", "video": "v3.mp4", "label": "DL3CAB1234", "camera": "cam2", "plate_category": "COMMERCIAL", "one_or_two_line": "one"},
        {"filename": "c1.jpg", "video": "v4.mp4", "label": "KA03MG2345", "camera": "cam2", "plate_category": "EV", "one_or_two_line": "two"},
        {"filename": "d1.jpg", "video": "v5.mp4", "label": "22BH1234AA", "camera": "cam3", "plate_category": "RENTAL", "one_or_two_line": "one"},
        {"filename": "e1.jpg", "video": "v6.mp4", "label": "GJ01AB5678", "camera": "cam3", "plate_category": "PRIVATE", "one_or_two_line": "one"},
    ]
    tr, va, te = split_by_plate_and_video(rows, val_frac=0.2, test_frac=0.2, seed=42)

    splits = [tr, va, te]
    for i in range(3):
        for j in range(i + 1, 3):
            plates_i = {r["label"] for r in splits[i]}
            plates_j = {r["label"] for r in splits[j]}
            vids_i = {r["video"] for r in splits[i]}
            vids_j = {r["video"] for r in splits[j]}
            assert plates_i.isdisjoint(plates_j)
            assert vids_i.isdisjoint(vids_j)

    frozen_path = freeze_test_hashes(te, tmp_path / "frozen.json")
    data = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert "MH12DE1433" not in frozen_path.read_text(encoding="utf-8")
    assert data["count"] == len(te)

    stats = compute_dataset_stats(rows, rare_threshold=15)
    assert stats["by_camera"]["cam1"] == 2
    assert stats["by_plate_type"]["EV"] == 1
    assert stats["by_line_count"]["two"] == 1
    assert "Z" in stats["rare_chars"]


def test_synthetic_indian_plate_generator_train_only() -> None:
    rng = random.Random(123)
    for cat in ("PRIVATE", "COMMERCIAL", "EV", "RENTAL"):
        for two_line in (False, True):
            img, text, meta = generate_synthetic_plate(rng, split="train", category=cat, two_line=two_line)
            assert img.ndim == 3 and img.size > 0
            assert len(text) >= 8
            assert meta["plate_category"] == cat
            assert meta["one_or_two_line"] == ("two" if two_line else "one")

    dl_text, _, _ = sample_indian_plate_text(rng, plate_format="DELHI")
    bh_text, _, _ = sample_indian_plate_text(rng, plate_format="BH")
    assert dl_text.startswith("DL")
    assert "BH" in bh_text

    # Must strictly refuse non-train splits
    with pytest.raises(ValueError, match="TRAINING ONLY"):
        generate_synthetic_plate(rng, split="test")
    with pytest.raises(ValueError, match="TRAINING ONLY"):
        generate_synthetic_plate(rng, split="val")
