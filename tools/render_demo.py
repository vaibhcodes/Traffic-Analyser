"""Two-pass reproducible dashboard video renderer for NumberNetra (Phase 14).

Pass A (private, run via app.py): produces a run-bound trace containing source SHA-256,
presentation timestamps, track states, mask regions, and finalized events.
Pass B (this tool): NEVER runs OCR again, enforces causal timestamp ordering (zero
future-reading leakage), applies Phase 12 whole-frame redaction masks, resamples VFR
timestamps to constant 30 fps without looping, and renders the Phase 13 dashboard.

Usage:
  python tools/render_demo.py --source <authorized.mp4> --trace <private_trace.json> \
      --out outputs/public/numbernetra-full.mp4 --contact-sheet outputs/public/contact.png
  python tools/render_demo.py --check-inputs
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.dashboard import ANPRDashboardRenderer
from src.public_export import (
    apply_redaction_masks,
    masked_read_state,
    verify_public_export_authorization,
)
from src.voting import TrackState

TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
TARGET_FPS = 30.0
TARGET_DURATION_SEC = 49.53
TARGET_FRAME_COUNT = round(TARGET_DURATION_SEC * TARGET_FPS)  # 1486 frames
DEFAULT_CRF = 18


def compute_source_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resample_vfr_schedule(
    frame_timestamps_sec: list[float],
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_fps: float = TARGET_FPS,
) -> list[tuple[float, int]]:
    """Map constant-FPS output times to causal source frame indices (`t_src <= t_out`)."""
    if not frame_timestamps_sec:
        return []
    ts = sorted(float(t) for t in frame_timestamps_sec)
    t_end = float(end_sec) if end_sec is not None else ts[-1]
    if t_end < start_sec:
        raise ValueError("end_sec must be >= start_sec")
    step = 1.0 / max(float(target_fps), 1e-6)
    n_out = max(1, math.floor((t_end - start_sec) / step + 1e-9) + 1)
    schedule: list[tuple[float, int]] = []
    for k in range(n_out):
        t_out = round(start_sec + k * step, 6)
        idx = bisect.bisect_right(ts, t_out + 1e-9) - 1
        idx = max(0, min(len(ts) - 1, idx))
        schedule.append((t_out, idx))
    return schedule


def events_available_at(
    events: list[dict[str, Any]],
    *,
    t_sec: float,
    run_id: str,
) -> list[dict[str, Any]]:
    """Strictly return deduplicated events for `run_id` available at or before `t_sec`."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for ev in events:
        if str(ev.get("run_id", "")) != str(run_id):
            continue
        if float(ev.get("timestamp_sec", float("inf"))) > float(t_sec) + 1e-9:
            continue
        eid = str(ev.get("event_id", ""))
        if eid and eid in seen:
            continue
        if eid:
            seen.add(eid)
        out.append(ev)
    return out


def reconcile_trace_counts(
    events: list[dict[str, Any]],
    *,
    run_id: str,
) -> dict[str, int]:
    """Count each event_id once for `run_id`, excluding unrelated previous runs."""
    seen: set[str] = set()
    locked = review = no_read = 0
    for ev in events:
        if str(ev.get("run_id", "")) != str(run_id):
            continue
        eid = str(ev.get("event_id", ""))
        if eid and eid in seen:
            continue
        if eid:
            seen.add(eid)
        st = str(ev.get("status", "NO_READ")).upper()
        if st == "LOCKED":
            locked += 1
        elif st == "REVIEW":
            review += 1
        else:
            no_read += 1
    return {
        "locked": locked,
        "review": review,
        "no_read": no_read,
        "total": locked + review + no_read,
    }


def _reencode_h264_if_available(raw_mp4: Path, final_mp4: Path, *, crf: int = DEFAULT_CRF) -> str:
    if not (17 <= crf <= 20):
        raise ValueError("CRF must be in [17, 20] for public export quality.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if raw_mp4 != final_mp4:
            shutil.move(str(raw_mp4), str(final_mp4))
        return "mp4v_raw_ffmpeg_missing"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(raw_mp4),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if raw_mp4 != final_mp4 and raw_mp4.exists():
        raw_mp4.unlink()
    return "h264_yuv420p_faststart_silent"


def render_dashboard_from_trace(
    *,
    source_path: str | Path,
    trace: dict[str, Any],
    out_mp4: str | Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_fps: float = TARGET_FPS,
    crf: int = DEFAULT_CRF,
) -> dict[str, Any]:
    """Pass B: render the 1920x1080 dashboard video strictly from a validated private trace."""
    src_p = Path(source_path)
    if not src_p.exists():
        raise FileNotFoundError(f"Source video not found: {src_p}")

    verify_public_export_authorization(trace.get("authorization"))

    expected_sha = str(trace.get("source_sha256", "")).strip().lower()
    actual_sha = compute_source_sha256(src_p).lower()
    if not expected_sha or expected_sha != actual_sha:
        raise ValueError("Source video hash mismatch: trace does not match the provided source file.")

    run_id = str(trace.get("run_id", "")).strip()
    if not run_id:
        raise ValueError("Trace missing required 'run_id'.")

    frame_ts = list(trace.get("frame_timestamps_sec", []))
    if not frame_ts:
        raise ValueError("Trace missing 'frame_timestamps_sec'.")

    t_end = min(float(end_sec), frame_ts[-1]) if end_sec is not None else min(
        start_sec + TARGET_DURATION_SEC, float(frame_ts[-1])
    )
    schedule = resample_vfr_schedule(frame_ts, start_sec=start_sec, end_sec=t_end, target_fps=target_fps)
    short_cut = len(schedule) < TARGET_FRAME_COUNT

    cap = cv2.VideoCapture(str(src_p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {src_p}")

    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_p.with_suffix(".raw.mp4") if shutil.which("ffmpeg") else out_p
    writer = cv2.VideoWriter(
        str(raw_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(target_fps),
        (TARGET_WIDTH, TARGET_HEIGHT),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter for {raw_mp4}")

    dash = ANPRDashboardRenderer(
        width=TARGET_WIDTH,
        height=TARGET_HEIGHT,
        sidebar_width=480,
        engine_label=str(trace.get("engine_label", "UNCONFIGURED")),
    )
    zone_norm = trace.get("zone_rect_norm", [0.01, 0.67, 0.99, 0.97])
    all_events = list(trace.get("events", []))
    masks_by_frame = trace.get("masks_by_frame", {})
    review_complete = bool(trace.get("frame_review_complete", False))
    emitted_ids: set[str] = set()
    transition_frames: list[int] = []

    cached_idx = -1
    cached_frame: np.ndarray | None = None
    frames_written = 0

    try:
        for out_i, (t_out, src_idx) in enumerate(schedule):
            if src_idx != cached_idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                cached_idx = src_idx
                cached_frame = frm
            assert cached_frame is not None

            regions = list(masks_by_frame.get(str(src_idx), []))
            redacted = apply_redaction_masks(
                cached_frame,
                regions,
                frame_review_complete=review_complete,
            )

            # Strictly causal event updates (zero future leakage)
            avail = events_available_at(all_events, t_sec=t_out - start_sec, run_id=run_id)
            for ev in avail:
                eid = str(ev.get("event_id", ""))
                if eid in emitted_ids:
                    continue
                emitted_ids.add(eid)
                transition_frames.append(out_i)
                st = TrackState(
                    track_id=int(ev.get("track_id", 0)),
                    vehicle_type=str(ev.get("vehicle_type", "VEHICLE")),
                    first_seen_frame=src_idx,
                    last_seen_frame=src_idx,
                    status=str(ev.get("status", "NO_READ")),
                    voted_text=masked_read_state(str(ev.get("status", "NO_READ"))),
                    voted_formatted=masked_read_state(str(ev.get("status", "NO_READ"))),
                    voted_confidence=float(ev.get("confidence", 0.0)),
                    plate_category="REDACTED",
                    format_type="REDACTED",
                    evidence_count=int(ev.get("reads", 0)),
                )
                dash.record_closed_track(st, t_out - start_sec)

            fh, fw = redacted.shape[:2]
            zbox = (
                int(zone_norm[0] * fw),
                int(zone_norm[1] * fh),
                int(zone_norm[2] * fw),
                int(zone_norm[3] * fh),
            )
            rendered = dash.render(
                frame=redacted,
                vehicles=[],
                tracks={},
                zone_rect_px=zbox,
                in_zone_count=0,
                elapsed_sec=t_out - start_sec,
                is_live=False,
            )
            writer.write(rendered)
            frames_written += 1
    finally:
        cap.release()
        writer.release()

    codec_status = _reencode_h264_if_available(raw_mp4, out_p, crf=crf)
    return {
        "schema": "numbernetra-render-demo-v1",
        "run_id": run_id,
        "output_path": str(out_p),
        "width": TARGET_WIDTH,
        "height": TARGET_HEIGHT,
        "fps": float(target_fps),
        "frames_written": frames_written,
        "duration_sec": round(frames_written / float(target_fps), 3),
        "short_cut": short_cut,
        "codec_status": codec_status,
        "transition_frames": transition_frames,
        "reconciled_counts": reconcile_trace_counts(all_events, run_id=run_id),
        "ffprobe": verify_video_with_ffprobe(out_p),
    }


def build_contact_sheet(
    video_path: str | Path,
    out_png: str | Path,
    *,
    interval_sec: float = 2.0,
    transition_frames: list[int] | None = None,
    thumb_width: int = 480,
    cols: int = 4,
) -> dict[str, Any]:
    """Generate a review contact sheet at regular intervals plus every transition frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for contact sheet: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(fps * interval_sec))
    indices = sorted(set(range(0, max(total, 1), step)) | {f for f in (transition_frames or []) if 0 <= f < total})

    thumbs: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        fh, fw = frame.shape[:2]
        th = max(1, round(fh * (thumb_width / float(fw))))
        t = cv2.resize(frame, (thumb_width, th), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"f={idx} ({idx / fps:.2f}s)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (67, 217, 208), 2)
        thumbs.append(t)
    cap.release()

    if not thumbs:
        raise RuntimeError("No frames decoded for contact sheet.")

    th, tw = thumbs[0].shape[:2]
    rows = math.ceil(len(thumbs) / float(cols))
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = t

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), sheet)
    return {"output_png": str(out_p), "samples": len(thumbs), "indices": indices}


def verify_video_with_ffprobe(video_path: str | Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"status": "NOT MEASURED", "reason": "ffprobe not installed"}
    res = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return {"status": "FAILED", "stderr": res.stderr.strip()}
    return {"status": "OK", "probe": json.loads(res.stdout)}


def missing_input_checklist() -> dict[str, Any]:
    return {
        "ffmpeg_installed": bool(shutil.which("ffmpeg")),
        "ffprobe_installed": bool(shutil.which("ffprobe")),
        "models_dir_exists": Path("models").exists(),
        "datasets_dir_exists": Path("datasets").exists(),
        "authorized_public_master_video": "MISSING",
        "authorization_json": "MISSING",
        "pass_a_private_trace": "MISSING",
        "status": "NOT MEASURED — awaiting authorized Indian footage, weights, ML runtime, and ffmpeg/ffprobe",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-pass NumberNetra dashboard video renderer")
    parser.add_argument("--check-inputs", action="store_true", help="Print missing-input checklist and exit")
    parser.add_argument("--source", default=None, help="Authorized Indian master video path")
    parser.add_argument("--trace", default=None, help="Private Pass-A trace JSON path")
    parser.add_argument("--out", default="outputs/public/numbernetra-full.mp4")
    parser.add_argument("--contact-sheet", default=None)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float, default=None)
    parser.add_argument("--crf", type=int, default=DEFAULT_CRF)
    args = parser.parse_args()

    if args.check_inputs or not (args.source and args.trace):
        print(json.dumps(missing_input_checklist(), indent=2))
        return

    trace_data = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    meta = render_dashboard_from_trace(
        source_path=args.source,
        trace=trace_data,
        out_mp4=args.out,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        crf=args.crf,
    )
    if args.contact_sheet:
        meta["contact_sheet"] = build_contact_sheet(
            args.out,
            args.contact_sheet,
            transition_frames=meta["transition_frames"],
        )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
