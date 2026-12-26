"""Create the 15-second LinkedIn cut, 4:5 vertical mobile option, poster PNG & README GIF (Phase 15).

Never modifies the approved Phase 14 long cut (`outputs/public/numbernetra-full.mp4`).
Never splices observations from different vehicles into one story.
Never counts export FPS as measured model inference speed.
Never fabricates release URLs or broken README links.

Usage:
  python tools/make_linkedin_cut.py --check-inputs
  python tools/make_linkedin_cut.py --master outputs/public/numbernetra-full.mp4 --start-sec 3.0
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LINKEDIN_DURATION_SEC = 15.0
LINKEDIN_FPS = 30.0
LINKEDIN_FRAMES = round(LINKEDIN_DURATION_SEC * LINKEDIN_FPS)  # 450 frames
REPO_FOOTER_TEXT = "github.com/vaibhcodes/number-netra"


def validate_cut_window(
    start_sec: float,
    duration_sec: float,
    *,
    master_duration_sec: float,
) -> tuple[float, float]:
    """Validate that a continuous `[start_sec, start_sec + duration_sec]` window fits inside master."""
    s = float(start_sec)
    d = float(duration_sec)
    if s < 0.0:
        raise ValueError("start_sec must be >= 0.0")
    if d <= 0.0:
        raise ValueError("duration_sec must be > 0.0")
    end_sec = s + d
    if end_sec > float(master_duration_sec) + 1e-6:
        raise ValueError(
            f"Requested cut [{s:.2f}s, {end_sec:.2f}s] exceeds master duration ({master_duration_sec:.2f}s)."
        )
    return s, end_sec


def recompose_mobile_4x5(
    frame_1920x1080: np.ndarray,
    *,
    left_width: int = 1440,
    out_width: int = 1080,
    out_height: int = 1350,
) -> np.ndarray:
    """Vertically stack the traffic feed (top) and decision sidebar (bottom) in 4:5 (1080x1350).

    Never center-crops away the decision panel.
    """
    road = frame_1920x1080[:, :left_width]
    sidebar = frame_1920x1080[:, left_width:]
    canvas = np.full((out_height, out_width, 3), (32, 19, 11), dtype=np.uint8)

    # Top region for road (1440x1080 -> 1080x810, zero horizontal crop)
    rh, rw = road.shape[:2]
    top_max_h = 810
    sc_r = min(out_width / float(rw), top_max_h / float(rh))
    nrw, nrh = max(1, round(rw * sc_r)), max(1, round(rh * sc_r))
    road_r = cv2.resize(road, (nrw, nrh), interpolation=cv2.INTER_AREA)
    rox = (out_width - nrw) // 2
    canvas[0:nrh, rox : rox + nrw] = road_r

    # Bottom region for decision sidebar (480x1080 -> scaled to fit 1080x540)
    sh, sw = sidebar.shape[:2]
    bot_y0 = top_max_h
    bot_h = out_height - bot_y0
    sc_s = min(out_width / float(sw), bot_h / float(sh))
    nsw, nsh = max(1, round(sw * sc_s)), max(1, round(sh * sc_s))
    side_r = cv2.resize(sidebar, (nsw, nsh), interpolation=cv2.INTER_AREA)
    sox = (out_width - nsw) // 2
    soy = bot_y0 + (bot_h - nsh) // 2
    canvas[soy : soy + nsh, sox : sox + nsw] = side_r
    return canvas


def _fmt_srt_ts(seconds: float) -> str:
    ms_total = max(0, round(float(seconds) * 1000.0))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_caption_srt(
    captions: list[dict[str, Any]],
    *,
    max_duration_sec: float = LINKEDIN_DURATION_SEC,
) -> tuple[str, str]:
    """Validate ordered non-overlapping captions and return `(srt_text, plain_transcript)`."""
    srt_blocks: list[str] = []
    txt_lines: list[str] = []
    prev_end = 0.0
    for idx, cap in enumerate(captions, start=1):
        s = float(cap["start_sec"])
        e = float(cap["end_sec"])
        text = str(cap.get("text", "")).strip()
        if s < prev_end - 1e-6 or e <= s:
            raise ValueError(f"Caption #{idx} out of order or invalid range: [{s}, {e}]")
        if e > max_duration_sec + 1e-6:
            raise ValueError(f"Caption #{idx} end_sec {e} exceeds cut duration {max_duration_sec}")
        prev_end = e
        srt_blocks.append(f"{idx}\n{_fmt_srt_ts(s)} --> {_fmt_srt_ts(e)}\n{text}\n")
        txt_lines.append(f"[{s:05.2f}s-{e:05.2f}s] {text}")
    return "\n".join(srt_blocks), "\n".join(txt_lines) + ("\n" if txt_lines else "")


def build_ffmpeg_gif_cmd(
    src_mp4: str | Path,
    out_gif: str | Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float = 7.0,
    width: int = 880,
    fps: int = 12,
) -> list[str]:
    """Build a single-call ffmpeg palettegen+paletteuse dithered GIF command."""
    if not (6.0 <= float(duration_sec) <= 8.0):
        raise ValueError("README GIF duration must be between 6.0 and 8.0 seconds.")
    if not (800 <= int(width) <= 960):
        raise ValueError("README GIF width must be between 800 and 960 pixels.")
    if not (10 <= int(fps) <= 12):
        raise ValueError("README GIF fps must be between 10 and 12.")
    filt = (
        f"fps={fps},scale={width}:-1:flags=lanczos,"
        "split[s0][s1];[s0]palettegen=stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=5"
    )
    return [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
        "-i",
        str(src_mp4),
        "-vf",
        filt,
        "-loop",
        "0",
        str(out_gif),
    ]


def build_readme_thumbnail_markdown(
    poster_rel_path: str,
    *,
    video_url: str | None = None,
    alt_text: str = "NumberNetra Dashboard Replay Preview",
) -> str | None:
    """Return clickable Markdown thumbnail ONLY when a verified public video URL exists."""
    if not video_url or not str(video_url).strip().startswith(("http://", "https://")):
        return None
    return f"[![{alt_text}]({poster_rel_path})]({str(video_url).strip()})"


def _stamp_small_footer(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    h = out.shape[0]
    cv2.putText(
        out,
        REPO_FOOTER_TEXT,
        (28, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (208, 217, 67),
        1,
        cv2.LINE_AA,
    )
    return out


def cut_linkedin_clip(
    *,
    master_mp4: str | Path,
    out_dir: str | Path = "outputs/public",
    start_sec: float = 0.0,
    duration_sec: float = LINKEDIN_DURATION_SEC,
    captions: list[dict[str, Any]] | None = None,
    make_mobile: bool = False,
) -> dict[str, Any]:
    """Slice a continuous LinkedIn cut from an approved Phase 14 master without altering it."""
    master_p = Path(master_mp4)
    if not master_p.exists():
        raise FileNotFoundError(f"Approved Phase 14 master not found: {master_p}")

    cap = cv2.VideoCapture(str(master_p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open master video: {master_p}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or LINKEDIN_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    master_dur = total_frames / max(fps, 1e-6)
    s_sec, e_sec = validate_cut_window(start_sec, duration_sec, master_duration_sec=master_dur)

    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_d / "numbernetra-linkedin-15s.raw.mp4" if shutil.which("ffmpeg") else out_d / "numbernetra-linkedin-15s.mp4"
    final_mp4 = out_d / "numbernetra-linkedin-15s.mp4"
    poster_png = out_d / "numbernetra-poster.png"
    srt_path = out_d / "numbernetra-linkedin-15s.srt"
    txt_path = out_d / "numbernetra-linkedin-15s.txt"

    start_frame = round(s_sec * fps)
    n_frames = round(duration_sec * LINKEDIN_FPS)
    writer = cv2.VideoWriter(
        str(raw_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        LINKEDIN_FPS,
        (1920, 1080),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter for {raw_mp4}")

    mobile_mp4 = out_d / "numbernetra-linkedin-15s-4x5.mp4"
    mob_writer = None
    if make_mobile:
        mob_writer = cv2.VideoWriter(
            str(mobile_mp4),
            cv2.VideoWriter_fourcc(*"mp4v"),
            LINKEDIN_FPS,
            (1080, 1350),
        )
        if not mob_writer.isOpened():
            writer.release()
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter for {mobile_mp4}")

    frames_written = 0
    poster_written = False
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for i in range(n_frames):
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            stamped = _stamp_small_footer(frm)
            writer.write(stamped)
            if mob_writer is not None:
                mob_writer.write(recompose_mobile_4x5(stamped))
            if not poster_written and i == min(n_frames - 1, round(n_frames * 0.2)):
                cv2.imwrite(str(poster_png), stamped)
                poster_written = True
            frames_written += 1
    finally:
        cap.release()
        writer.release()
        if mob_writer is not None:
            mob_writer.release()

    codec_status = "mp4v_raw_ffmpeg_missing"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg, "-y", "-i", str(raw_mp4), "-an",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-movflags", "+faststart", str(final_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if raw_mp4 != final_mp4 and raw_mp4.exists():
            raw_mp4.unlink()
        codec_status = "h264_yuv420p_faststart_silent"

    srt_text, plain_text = build_caption_srt(captions or [], max_duration_sec=duration_sec)
    srt_path.write_text(srt_text, encoding="utf-8")
    txt_path.write_text(plain_text, encoding="utf-8")

    return {
        "schema": "numbernetra-linkedin-cut-v1",
        "start_sec": s_sec,
        "end_sec": e_sec,
        "duration_sec": round(frames_written / LINKEDIN_FPS, 3),
        "frames_written": frames_written,
        "codec_status": codec_status,
        "export_fps_is_not_model_speed": True,
        "mp4_path": str(final_mp4),
        "mp4_bytes": final_mp4.stat().st_size if final_mp4.exists() else 0,
        "mobile_mp4": str(mobile_mp4) if make_mobile else None,
        "poster_png": str(poster_png),
        "poster_bytes": poster_png.stat().st_size if poster_png.exists() else 0,
        "srt_path": str(srt_path),
        "txt_path": str(txt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Make 15s LinkedIn cut & README preview from Phase 14 master")
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--master", default="outputs/public/numbernetra-full.mp4")
    parser.add_argument("--out-dir", default="outputs/public")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=LINKEDIN_DURATION_SEC)
    parser.add_argument("--mobile", action="store_true", help="Also export 4:5 vertical stacked mobile cut")
    args = parser.parse_args()

    master_p = Path(args.master)
    if args.check_inputs or not master_p.exists():
        print(
            json.dumps(
                {
                    "master_exists": master_p.exists(),
                    "master_path": str(master_p),
                    "ffmpeg_installed": bool(shutil.which("ffmpeg")),
                    "status": "NOT GENERATED — awaiting approved Phase 14 master video and ffmpeg",
                },
                indent=2,
            )
        )
        return

    meta = cut_linkedin_clip(
        master_mp4=master_p,
        out_dir=args.out_dir,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        make_mobile=args.mobile,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
