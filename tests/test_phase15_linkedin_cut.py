"""TDD tests for Phase 15: 15s LinkedIn cut, 4:5 vertical recomposition, SRT & README preview."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def test_constants_and_window_validation() -> None:
    from tools.make_linkedin_cut import LINKEDIN_DURATION_SEC, LINKEDIN_FPS, LINKEDIN_FRAMES, validate_cut_window

    assert LINKEDIN_DURATION_SEC == 15.0
    assert LINKEDIN_FPS == 30.0
    assert LINKEDIN_FRAMES == 450

    assert validate_cut_window(5.0, 15.0, master_duration_sec=49.53) == (5.0, 20.0)
    with pytest.raises(ValueError, match="exceeds"):
        validate_cut_window(40.0, 15.0, master_duration_sec=49.53)


def test_mobile_4x5_recompose_preserves_both_road_and_sidebar() -> None:
    from tools.make_linkedin_cut import recompose_mobile_4x5

    # Distinct colors on left traffic panel (blue-ish) vs right decision sidebar (green-ish)
    src = np.zeros((1080, 1920, 3), dtype=np.uint8)
    src[:, :1440] = (200, 100, 20)
    src[:, 1440:] = (40, 210, 60)

    mobile = recompose_mobile_4x5(src)
    assert mobile.shape == (1350, 1080, 3)  # 4:5 vertical
    # Top half must contain road panel; bottom half must contain sidebar decision panel
    assert int(mobile[300, 540, 0]) > 150
    assert int(mobile[1050, 540, 1]) > 150


def test_srt_transcript_and_gif_command_constraints() -> None:
    from tools.make_linkedin_cut import (
        build_caption_srt,
        build_ffmpeg_gif_cmd,
        build_readme_thumbnail_markdown,
    )

    captions = [
        {"start_sec": 0.0, "end_sec": 2.0, "text": "NumberNetra — REPLAY"},
        {"start_sec": 2.0, "end_sec": 6.0, "text": "Vehicle enters monitoring zone"},
    ]
    srt, txt = build_caption_srt(captions, max_duration_sec=15.0)
    assert "00:00:00,000 --> 00:00:02,000" in srt
    assert "Vehicle enters monitoring zone" in txt

    # Out-of-order captions rejected
    with pytest.raises(ValueError, match="order"):
        build_caption_srt([captions[1], captions[0]], max_duration_sec=15.0)

    cmd = build_ffmpeg_gif_cmd("in.mp4", "out.gif", start_sec=2.0, duration_sec=7.0, width=880, fps=12)
    joined = " ".join(cmd)
    assert "palettegen" in joined and "paletteuse" in joined
    assert "scale=880:-1" in joined

    with pytest.raises(ValueError, match="duration"):
        build_ffmpeg_gif_cmd("in.mp4", "out.gif", start_sec=0.0, duration_sec=3.0, width=880, fps=12)

    # Never fabricates a video link when video_url is None
    assert build_readme_thumbnail_markdown("outputs/public/poster.png", video_url=None) is None
    md = build_readme_thumbnail_markdown(
        "docs/poster.png",
        video_url="https://github.com/vaibhcodes/number-netra/releases/tag/v1.0",
    )
    assert md is not None and "https://github.com/vaibhcodes/number-netra/releases/tag/v1.0" in md


def test_cut_linkedin_clip_exports_poster_and_keeps_master_untouched(tmp_path: Path) -> None:
    from tools.make_linkedin_cut import cut_linkedin_clip

    master = tmp_path / "master.mp4"
    w = cv2.VideoWriter(str(master), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080))
    for i in range(60):  # 2s synthetic fixture clip
        f = np.full((1080, 1920, 3), 40 + (i * 2) % 100, dtype=np.uint8)
        w.write(f)
    w.release()
    orig_size = master.stat().st_size

    out_dir = tmp_path / "pub"
    meta = cut_linkedin_clip(
        master_mp4=master,
        out_dir=out_dir,
        start_sec=0.0,
        duration_sec=2.0,
        captions=[{"start_sec": 0.0, "end_sec": 2.0, "text": "NumberNetra — REPLAY"}],
    )
    assert master.stat().st_size == orig_size
    assert meta["frames_written"] == 60
    assert meta["export_fps_is_not_model_speed"] is True
    assert Path(meta["poster_png"]).exists()
    assert Path(meta["srt_path"]).exists()
    assert Path(meta["txt_path"]).exists()
    assert meta["mp4_bytes"] > 0
