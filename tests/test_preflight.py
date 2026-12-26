"""TDD tests for tools/preflight.py (no real weights or network downloads)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from tools.preflight import check_model_artifacts, inspect_video_source, run_preflight


def _write_test_clip(path: Path, fps: float = 15.0, frames: int = 5) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for _ in range(frames):
        writer.write(np.full((240, 320, 3), 128, dtype=np.uint8))
    writer.release()
    return path


def _load_cfg() -> dict:
    with open("config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_missing_video_fails_cleanly(tmp_path: Path) -> None:
    res = inspect_video_source(str(tmp_path / "does_not_exist.mp4"))
    assert res["ok"] is False
    assert "missing" in res["error"].lower()


def test_zero_fps_metadata_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clip = _write_test_clip(tmp_path / "clip.mp4")

    class ZeroFpsCap:
        def __init__(self, _src):
            pass

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 0.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 10.0
            return 0.0

        def read(self):
            return True, np.zeros((240, 320, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", ZeroFpsCap)
    res = inspect_video_source(str(clip))
    assert res["ok"] is False
    assert "fps" in res["error"].lower()


def test_absent_and_incompatible_model_weights_explain_phase(tmp_path: Path) -> None:
    cfg = _load_cfg()
    cfg["models"]["vehicle_model"] = str(tmp_path / "missing_vehicle.pt")
    cfg["models"]["plate_model"] = str(tmp_path / "missing_plate.pt")
    cfg["models"]["paddle_rec_model_dir"] = str(tmp_path / "missing_rec")

    res = check_model_artifacts(cfg, mode="full_anpr")
    assert res["ok"] is False
    joined = " ".join(res["missing"])
    assert "Phase 07" in joined
    assert "Phase 08" in joined

    # Incompatible OCR dir (missing inference.pdiparams / character_dict)
    bad_rec = tmp_path / "bad_rec"
    bad_rec.mkdir()
    (bad_rec / "inference.yml").write_text("Global: {}\n", encoding="utf-8")
    cfg["models"]["paddle_rec_model_dir"] = str(bad_rec)
    res2 = check_model_artifacts(cfg, mode="custom_ocr")
    assert res2["ok"] is False
    assert any("incompatible" in m.lower() or "missing" in m.lower() for m in res2["missing"])


def test_writer_failure_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clip = _write_test_clip(tmp_path / "ok.mp4")

    class BrokenWriter:
        def __init__(self, *args, **kwargs):
            pass

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", BrokenWriter)
    report = run_preflight("config.yaml", str(clip), mode="vehicle_only", probe_writer_dir=str(tmp_path))
    assert report["writer"]["ok"] is False
    assert report["overall_ok"] is False
    # Privacy check: report must not leak absolute directory path of source clip
    assert str(tmp_path) not in str(report)
