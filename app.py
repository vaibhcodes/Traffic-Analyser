"""CLI Runner for the Indian ANPR Control Center.

Usage:
  python app.py --source path/to/indian_cctv.mp4 --output outputs/indian_anpr.mp4
  python app.py --source 0 --show
  python app.py --source path/to/indian_cctv.mp4 --max-frames 300 --output outputs/preview.mp4
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.metadata
import json
import logging
import time
from pathlib import Path
from typing import Any

import cv2

from eval.metrics import detect_hardware
from src.config import load_and_validate_config
from src.dashboard import ANPRDashboardRenderer
from src.detector import VehicleAndPlateDetector
from src.ocr_engine import PlateOCREngine
from src.preprocess import estimate_sharpness
from src.public_export import (
    apply_redaction_masks,
    build_opaque_filename,
    make_opaque_id,
    mask_region_irreversible,
    masked_read_state,
    sanitize_public_event,
    verify_public_export_authorization,
)
from src.storage import EventStore, cleanup_old_crops
from src.stream import ResilientVideoCapture, is_live_source
from src.voting import MultiFrameVoter, TrackState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("indian_anpr")


def load_config(path: str | Path) -> dict[str, Any]:
    return load_and_validate_config(path)


def compute_zone_rect_px(
    frame_shape: tuple[int, int, int],
    norm_rect: list[float],
) -> tuple[int, int, int, int]:
    h, w = frame_shape[:2]
    x1 = max(0, min(w - 1, int(norm_rect[0] * w)))
    y1 = max(0, min(h - 1, int(norm_rect[1] * h)))
    x2 = max(x1 + 1, min(w, int(norm_rect[2] * w)))
    y2 = max(y1 + 1, min(h, int(norm_rect[3] * h)))
    return x1, y1, x2, y2


def vehicle_in_zone(
    vbox: tuple[int, int, int, int],
    zbox: tuple[int, int, int, int],
    min_overlap: float = 0.15,
) -> bool:
    vx1, vy1, vx2, vy2 = vbox
    zx1, zy1, zx2, zy2 = zbox
    ix1, iy1 = max(vx1, zx1), max(vy1, zy1)
    ix2, iy2 = min(vx2, zx2), min(vy2, zy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    varea = max((vx2 - vx1) * (vy2 - vy1), 1)
    return (inter / float(varea)) >= min_overlap


class TrackGeometryRecorder:
    """Record per-track frame/time spans and box geometry for private eval matching sidecars."""

    def __init__(self, video_id: str, run_id: str) -> None:
        self.video_id = video_id
        self.run_id = run_id
        self._active: dict[int, dict[str, Any]] = {}
        self.closed_records: list[dict[str, Any]] = []

    def record(
        self,
        track_id: int,
        frame_idx: int,
        time_sec: float,
        bbox: tuple[int, int, int, int] | list[float],
    ) -> None:
        box = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
        rec = self._active.get(track_id)
        if rec is None:
            rec = {
                "video_id": self.video_id,
                "run_id": self.run_id,
                "track_id": int(track_id),
                "track_instance": f"{self.video_id}:{self.run_id}:{int(track_id)}:{int(frame_idx)}",
                "first_frame": int(frame_idx),
                "last_frame": int(frame_idx),
                "first_time_sec": round(float(time_sec), 4),
                "last_time_sec": round(float(time_sec), 4),
                "bbox": box,
                "frame_bboxes": {str(int(frame_idx)): box},
            }
            self._active[track_id] = rec
        else:
            rec["last_frame"] = int(frame_idx)
            rec["last_time_sec"] = round(float(time_sec), 4)
            rec["frame_bboxes"][str(int(frame_idx))] = box

    def close(self, track_id: int) -> dict[str, Any] | None:
        rec = self._active.pop(track_id, None)
        if rec is not None:
            self.closed_records.append(rec)
        return rec


def save_event_row(
    st: TrackState,
    elapsed_sec: float,
    events: list[dict[str, Any]],
    crops_dir: Path,
    store: EventStore | None = None,
    *,
    run_id: str = "",
    event_id: str = "",
    persist_crop: bool = True,
    public_export: bool = False,
    track_alias: str = "",
    cleared: bool = False,
) -> dict[str, Any]:
    active_run = run_id or "run"
    active_evt = event_id or make_opaque_id("evt", f"{active_run}:{st.track_id}:{elapsed_sec:.4f}")
    crop_path = ""
    if persist_crop and not public_export and st.best_crop is not None and st.best_crop.size > 0:
        crops_dir.mkdir(parents=True, exist_ok=True)
        fname = build_opaque_filename(active_run, active_evt, ".jpg")
        fpath = crops_dir / fname
        if fpath.exists():
            raise FileExistsError(f"Refusing to overwrite existing event crop: {fpath.name}")
        cv2.imwrite(str(fpath), st.best_crop)
        crop_path = str(fpath)

    is_valid_indian = st.status == "LOCKED" and st.format_type != "UNKNOWN" and bool(st.voted_text)
    raw_row = {
        "run_id": active_run,
        "event_id": active_evt,
        "track_id": st.track_id,
        "vehicle_type": st.vehicle_type,
        "status": st.status,
        "plate_text": st.voted_text or "NO_READ",
        "plate_formatted": st.voted_formatted or "NO READ",
        "plate_category": st.plate_category,
        "format_type": st.format_type,
        "is_valid_indian": is_valid_indian,
        "confidence": round(float(st.voted_confidence), 4),
        "consensus_score": round(float(st.voted_confidence), 4),
        "reads": len(st.observations),
        "evidence_count": st.evidence_count,
        "decision_reason": st.decision_reason,
        "timestamp_sec": round(float(elapsed_sec), 2),
        "crop_path": crop_path,
    }
    if public_export:
        alias = track_alias or make_opaque_id("veh", f"{active_run}:{st.track_id}", length=8)
        row = sanitize_public_event(
            raw_row,
            run_id=active_run,
            event_id=active_evt,
            track_alias=alias,
            cleared=cleared,
        )
        # Keep SQLite column compatibility without storing raw plate text when un-cleared
        db_row = {
            **row,
            "track_id": 0,
            "is_valid_indian": row["is_valid_indian"],
        }
    else:
        row = raw_row
        db_row = raw_row

    events.append(row)
    if store is not None:
        store.insert_event(db_row)
    return row


def _collect_versions() -> dict[str, str | None]:
    pkgs = ("numpy", "opencv-python", "ultralytics", "paddlepaddle", "paddleocr", "onnxruntime")
    out: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def run_pipeline(
    source: str,
    config_path: str = "config.yaml",
    output_path: str | None = None,
    show: bool = False,
    max_frames: int | None = None,
    debug_heuristic: bool = False,
    device: str | None = None,
    video_id: str | None = None,
    run_id: str | None = None,
    geometry_sidecar_path: str | None = None,
    warmup_frames: int = 0,
    timing_json_path: str | None = None,
    seed: int | None = None,
    public_export: bool = False,
    authorization: dict[str, Any] | None = None,
    frame_review_complete: bool = False,
    manual_mask_tracks: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if public_export:
        verify_public_export_authorization(authorization)
    cfg = load_config(config_path)
    m_cfg = cfg["models"]
    t_cfg = cfg["tracking"]
    z_cfg = cfg["monitoring_zone"]
    p_cfg = cfg["preprocessing"]
    v_cfg = cfg["voting"]
    d_cfg = cfg["dashboard"]

    detector = VehicleAndPlateDetector(
        vehicle_model_path=m_cfg["vehicle_model"],
        vehicle_classes=m_cfg.get("vehicle_classes"),
        vehicle_conf=m_cfg["vehicle_conf"],
        vehicle_iou=m_cfg["vehicle_iou"],
        tracker_cfg=t_cfg["tracker_cfg"],
        plate_model_path=m_cfg.get("plate_model"),
        plate_conf=m_cfg["plate_conf"],
        plate_imgsz=int(m_cfg.get("plate_imgsz", 640)),
        plate_mode=str(m_cfg.get("plate_mode", "full_frame")),
        plate_min_width=m_cfg["plate_min_width"],
        plate_min_height=m_cfg["plate_min_height"],
        debug_heuristic=debug_heuristic,
    )

    active_device = (device or str(m_cfg.get("device", "cpu"))).lower()
    use_gpu = active_device in ("gpu", "cuda")
    max_ocr_crops = int(v_cfg.get("max_ocr_crops_per_track", 5))
    hard_max_ocr_calls = int(v_cfg.get("hard_max_ocr_calls_per_track", max(max_ocr_crops, 8)))

    ocr = PlateOCREngine(
        backend=m_cfg.get("ocr_backend", "paddleocr"),
        paddle_model_name=m_cfg.get("paddle_model_name"),
        paddle_rec_model_dir=m_cfg.get("paddle_rec_model_dir"),
        allow_fallback=bool(m_cfg.get("allow_fallback", False)),
        fallback_backend=m_cfg.get("fallback_backend"),
        use_gpu=use_gpu,
        target_height=int(p_cfg.get("target_height", 64)),
        apply_denoise=bool(p_cfg.get("apply_denoise", False)),
        apply_clahe=bool(p_cfg.get("apply_clahe", False)),
        apply_sharpen=bool(p_cfg.get("apply_sharpen", False)),
        split_two_line=bool(p_cfg.get("split_two_line", True)),
        two_line_aspect_ratio=float(p_cfg.get("two_line_aspect_ratio", 0.38)),
    )

    voter = MultiFrameVoter(
        min_reads_to_lock=int(v_cfg["min_reads_to_lock"]),
        lock_confidence=float(v_cfg["lock_confidence"]),
        min_agreement=float(v_cfg.get("min_agreement", 0.65)),
        min_ocr_confidence=float(v_cfg["min_ocr_confidence"]),
        valid_format_bonus=float(v_cfg["valid_format_bonus"]),
        missing_frames_to_close=int(v_cfg["missing_frames_to_close"]),
        max_history_per_track=int(v_cfg["max_history_per_track"]),
        min_plate_width=int(v_cfg.get("min_plate_width", 48)),
        min_sharpness=float(v_cfg.get("min_sharpness", 0.0)),
        min_detector_conf=float(v_cfg.get("min_detector_conf", 0.0)),
        min_frame_gap=int(v_cfg.get("min_frame_gap", 0)),
        better_crop_margin=float(v_cfg.get("better_crop_margin", 0.08)),
        require_four_digits=bool(v_cfg.get("require_four_digits", True)),
        max_edits=int(v_cfg.get("max_edits", 2)),
    )

    dashboard = ANPRDashboardRenderer(
        width=int(d_cfg["width"]),
        height=int(d_cfg["height"]),
        sidebar_width=int(d_cfg["sidebar_width"]),
        engine_label=ocr.engine_label,
        max_recent_items=int(v_cfg.get("max_recent_items", 5)),
    )

    active_run_id = run_id or dt.datetime.now(dt.UTC).strftime("run_%Y%m%d_%H%M%SZ")
    live = is_live_source(source)
    source_mode = "live" if live else "recorded_replay"
    stream = ResilientVideoCapture(source)
    fps = stream.fps
    input_resolution = [int(stream.width), int(stream.height)]
    writer = None
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_p), fourcc, fps, (dashboard.width, dashboard.height))
        if not writer.isOpened():
            stream.release()
            raise RuntimeError(f"Failed to open VideoWriter for output path: {out_p}")

    crops_dir = Path(d_cfg.get("save_crops_dir", "outputs/crops"))
    cleanup_old_crops(crops_dir, float(d_cfg.get("crop_retention_days", 7)))
    store = EventStore(d_cfg.get("sqlite_db", "outputs/events.db"))
    events: list[dict[str, Any]] = []
    geom_recorder = (
        TrackGeometryRecorder(
            video_id=video_id or Path(source).stem or "source",
            run_id=active_run_id,
        )
        if geometry_sidecar_path
        else None
    )
    ocr_calls_per_track: dict[int, int] = {}
    total_ocr_calls = 0
    frame_idx = 0
    last_elapsed = 0.0
    stage_names = (
        "decode",
        "detect",
        "associate",
        "preprocess",
        "ocr",
        "vote",
        "render",
        "db",
        "encode",
        "total",
    )
    stage_latencies_ms: dict[str, list[float]] = {k: [] for k in stage_names}
    wall_start = time.perf_counter()

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break

            t_frame_start = time.perf_counter()
            t0 = t_frame_start
            ok, frame = stream.read()
            t_decode_ms = (time.perf_counter() - t0) * 1000.0
            if not ok or frame is None:
                break
            frame_idx += 1
            if input_resolution == [0, 0]:
                input_resolution = [int(frame.shape[1]), int(frame.shape[0])]

            elapsed_sec = stream.last_timestamp_sec
            last_elapsed = elapsed_sec
            zone_rect = compute_zone_rect_px(frame.shape, z_cfg["rect"])

            t0 = time.perf_counter()
            vehicles = detector.detect_and_track_vehicles(frame)
            t_detect_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            in_zone_vehicles = []
            for v in vehicles:
                v.in_zone = (not z_cfg.get("enabled", True)) or vehicle_in_zone(
                    v.bbox,
                    zone_rect,
                    float(z_cfg.get("min_vehicle_overlap", 0.15)),
                )
                voter.touch_track(v.track_id, v.label, frame_idx, v.in_zone)
                if geom_recorder is not None:
                    geom_recorder.record(v.track_id, frame_idx, elapsed_sec, v.bbox)
                if v.in_zone:
                    in_zone_vehicles.append(v)

            assigned_plates = detector.detect_and_assign_plates(frame, in_zone_vehicles)
            t_assoc_ms = (time.perf_counter() - t0) * 1000.0

            t_prep_ms = 0.0
            t_ocr_ms = 0.0
            t_vote_ms = 0.0
            for v in in_zone_vehicles:
                plate_det = assigned_plates.get(v.track_id)
                if plate_det is not None:
                    tp0 = time.perf_counter()
                    px1, py1, px2, py2 = plate_det.bbox
                    crop = frame[py1:py2, px1:px2]
                    # OCR only the best few crops per track
                    used_calls = ocr_calls_per_track.get(v.track_id, 0)
                    if used_calls >= hard_max_ocr_calls:
                        t_prep_ms += (time.perf_counter() - tp0) * 1000.0
                        continue
                    sharp = estimate_sharpness(crop)
                    if used_calls >= max_ocr_crops:
                        cur_st = voter.tracks.get(v.track_id)
                        est_score = (plate_det.conf * 0.7) + (min(sharp, 400.0) / 400.0) * 0.3
                        if cur_st and est_score <= cur_st.best_crop_score + voter.better_crop_margin:
                            t_prep_ms += (time.perf_counter() - tp0) * 1000.0
                            continue
                    t_prep_ms += (time.perf_counter() - tp0) * 1000.0

                    ocr_calls_per_track[v.track_id] = used_calls + 1
                    total_ocr_calls += 1
                    to0 = time.perf_counter()
                    text, conf = ocr.read_plate(crop, plate_class=plate_det.cls_name)
                    t_ocr_ms += (time.perf_counter() - to0) * 1000.0

                    tv0 = time.perf_counter()
                    st = voter.add_observation(
                        track_id=v.track_id,
                        vehicle_type=v.label,
                        frame_idx=frame_idx,
                        raw_text=text,
                        confidence=conf,
                        crop=crop,
                        detector_conf=plate_det.conf,
                    )
                    dashboard.update_spotlight(st)
                    t_vote_ms += (time.perf_counter() - tv0) * 1000.0

            tv0 = time.perf_counter()
            stale_closed = voter.finalize_stale_tracks(frame_idx)
            t_vote_ms += (time.perf_counter() - tv0) * 1000.0

            t_db_ms = 0.0
            for closed in stale_closed:
                evt_id = make_opaque_id("evt", f"{active_run_id}:{closed.track_id}:{frame_idx}")
                alias = make_opaque_id("veh", f"{active_run_id}:{closed.track_id}", length=8)
                if public_export:
                    closed_pub = TrackState(
                        track_id=closed.track_id,
                        vehicle_type=closed.vehicle_type,
                        first_seen_frame=closed.first_seen_frame,
                        last_seen_frame=closed.last_seen_frame,
                        status=closed.status,
                        voted_text=masked_read_state(closed.status),
                        voted_formatted=masked_read_state(closed.status),
                        voted_confidence=closed.voted_confidence,
                        plate_category="REDACTED",
                        format_type="REDACTED",
                        best_crop=None,
                    )
                    dashboard.record_closed_track(closed_pub, elapsed_sec)
                else:
                    dashboard.record_closed_track(closed, elapsed_sec)
                td0 = time.perf_counter()
                row = save_event_row(
                    closed,
                    elapsed_sec,
                    events,
                    crops_dir,
                    store=store,
                    run_id=active_run_id,
                    event_id=evt_id,
                    persist_crop=not public_export,
                    public_export=public_export,
                    track_alias=alias,
                )
                t_db_ms += (time.perf_counter() - td0) * 1000.0
                if geom_recorder is not None:
                    g_rec = geom_recorder.close(closed.track_id)
                    if g_rec is not None:
                        g_rec["status"] = row["status"]
                        g_rec["plate_text"] = row["plate_text"]
                ocr_calls_per_track.pop(closed.track_id, None)

            in_zone_count = voter.active_in_zone_count(frame_idx)
            render_frame = frame
            render_tracks = voter.tracks
            if public_export:
                regions: list[dict[str, Any]] = []
                for tid, p_det in assigned_plates.items():
                    regions.append(
                        {"id": f"plate_{tid}", "kind": "plate", "bbox": p_det.bbox, "cleared": False}
                    )
                if manual_mask_tracks:
                    regions.extend(manual_mask_tracks.get(frame_idx, []))
                # Redact entire frame BEFORE scaling, crop composition, or dashboard rendering
                render_frame = apply_redaction_masks(
                    frame,
                    regions,
                    frame_review_complete=frame_review_complete,
                )
                # Mask spotlight crop & hide raw OCR text in overlays
                if dashboard.spot_crop is not None and dashboard.spot_crop.size > 0:
                    masked_c = dashboard.spot_crop.copy()
                    mask_region_irreversible(masked_c, (0, 0, masked_c.shape[1], masked_c.shape[0]))
                    dashboard.spot_crop = masked_c
                masked_lbl = masked_read_state(dashboard.spot_status)
                dashboard.spot_text = masked_lbl
                dashboard.spot_formatted = masked_lbl
                dashboard.spot_frame_text = masked_lbl
                dashboard.spot_is_valid_indian = False
                render_tracks = {
                    tid: TrackState(
                        track_id=st_t.track_id,
                        vehicle_type=st_t.vehicle_type,
                        first_seen_frame=st_t.first_seen_frame,
                        last_seen_frame=st_t.last_seen_frame,
                        in_zone=st_t.in_zone,
                        ever_in_zone=st_t.ever_in_zone,
                        status=st_t.status,
                        voted_text=masked_read_state(st_t.status),
                        voted_formatted=masked_read_state(st_t.status),
                        voted_confidence=st_t.voted_confidence,
                        plate_category="REDACTED",
                        format_type="REDACTED",
                    )
                    for tid, st_t in voter.tracks.items()
                }

            tr0 = time.perf_counter()
            dash_frame = dashboard.render(
                frame=render_frame,
                vehicles=vehicles,
                tracks=render_tracks,
                zone_rect_px=zone_rect,
                in_zone_count=in_zone_count,
                elapsed_sec=elapsed_sec,
                draw_all_vehicles=bool(d_cfg.get("draw_all_vehicles", True)),
                show_track_id=False if public_export else bool(d_cfg.get("show_track_id", False)),
                is_live=live,
            )
            t_render_ms = (time.perf_counter() - tr0) * 1000.0

            t_encode_ms = 0.0
            if writer is not None:
                te0 = time.perf_counter()
                writer.write(dash_frame)
                t_encode_ms = (time.perf_counter() - te0) * 1000.0
            if show:
                cv2.imshow("Indian ANPR Control Center", dash_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            t_total_ms = (time.perf_counter() - t_frame_start) * 1000.0
            if frame_idx > max(0, warmup_frames):
                stage_latencies_ms["decode"].append(round(t_decode_ms, 4))
                stage_latencies_ms["detect"].append(round(t_detect_ms, 4))
                stage_latencies_ms["associate"].append(round(t_assoc_ms, 4))
                stage_latencies_ms["preprocess"].append(round(t_prep_ms, 4))
                stage_latencies_ms["ocr"].append(round(t_ocr_ms, 4))
                stage_latencies_ms["vote"].append(round(t_vote_ms, 4))
                stage_latencies_ms["render"].append(round(t_render_ms, 4))
                stage_latencies_ms["db"].append(round(t_db_ms, 4))
                stage_latencies_ms["encode"].append(round(t_encode_ms, 4))
                stage_latencies_ms["total"].append(round(t_total_ms, 4))

            if frame_idx % 60 == 0:
                logger.info(
                    "Processed %d frames | read=%d review=%d no_read=%d in_zone=%d",
                    frame_idx,
                    dashboard.plates_read_count,
                    dashboard.review_count,
                    dashboard.no_read_count,
                    in_zone_count,
                )
    finally:
        stream.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    # Flush remaining open in-zone tracks at EOF / shutdown via the SAME shared decision function
    final_elapsed = last_elapsed
    for closed in voter.finalize_all_tracks(frame_idx):
        evt_id = make_opaque_id("evt", f"{active_run_id}:{closed.track_id}:{frame_idx}:eof")
        alias = make_opaque_id("veh", f"{active_run_id}:{closed.track_id}", length=8)
        if public_export:
            closed_pub = TrackState(
                track_id=closed.track_id,
                vehicle_type=closed.vehicle_type,
                first_seen_frame=closed.first_seen_frame,
                last_seen_frame=closed.last_seen_frame,
                status=closed.status,
                voted_text=masked_read_state(closed.status),
                voted_formatted=masked_read_state(closed.status),
                voted_confidence=closed.voted_confidence,
                plate_category="REDACTED",
                format_type="REDACTED",
                best_crop=None,
            )
            dashboard.record_closed_track(closed_pub, final_elapsed)
        else:
            dashboard.record_closed_track(closed, final_elapsed)
        td0 = time.perf_counter()
        row = save_event_row(
            closed,
            final_elapsed,
            events,
            crops_dir,
            store=store,
            run_id=active_run_id,
            event_id=evt_id,
            persist_crop=not public_export,
            public_export=public_export,
            track_alias=alias,
        )
        if frame_idx > max(0, warmup_frames):
            stage_latencies_ms["db"].append(round((time.perf_counter() - td0) * 1000.0, 4))
        if geom_recorder is not None:
            g_rec = geom_recorder.close(closed.track_id)
            if g_rec is not None:
                g_rec["status"] = row["status"]
                g_rec["plate_text"] = row["plate_text"]

    wall_clock_sec = round(time.perf_counter() - wall_start, 6)
    effective_fps = round(frame_idx / wall_clock_sec, 3) if wall_clock_sec > 0 and frame_idx > 0 else None
    real_time_capable = (
        bool(effective_fps >= fps) if (effective_fps is not None and fps > 0) else None
    )

    # Save CSV and JSON logs
    csv_path = Path(d_cfg.get("save_log_csv", "outputs/detections.csv"))
    json_path = Path(d_cfg.get("save_log_json", "outputs/detections.json"))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if events:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(events[0].keys()))
            writer_csv.writeheader()
            writer_csv.writerows(events)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(events, f, indent=2)

    if geom_recorder is not None and geometry_sidecar_path:
        sidecar_p = Path(geometry_sidecar_path)
        sidecar_p.parent.mkdir(parents=True, exist_ok=True)
        sidecar_p.write_text(json.dumps(geom_recorder.closed_records, indent=2), encoding="utf-8")

    timing_payload = {
        "run_id": active_run_id,
        "source_mode": source_mode,
        "input_resolution": input_resolution,
        "input_fps": fps,
        "hardware": detect_hardware(),
        "versions": _collect_versions(),
        "weights": {
            "vehicle_model": m_cfg.get("vehicle_model"),
            "plate_model": m_cfg.get("plate_model"),
            "paddle_model_name": m_cfg.get("paddle_model_name"),
            "paddle_rec_model_dir": m_cfg.get("paddle_rec_model_dir"),
        },
        "config": cfg,
        "seed": seed,
        "frames_processed": frame_idx,
        "warmup_frames": max(0, warmup_frames),
        "dropped_frames": stream.dropped_frames,
        "reconnect_count": stream.reconnect_count,
        "wall_clock_sec": wall_clock_sec,
        "effective_fps": effective_fps,
        "real_time_capable": real_time_capable,
        "stage_latencies_ms": stage_latencies_ms,
    }
    if timing_json_path:
        tp = Path(timing_json_path)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(json.dumps(timing_payload, indent=2), encoding="utf-8")

    summary = {
        "run_id": active_run_id,
        "public_export": public_export,
        "source_mode": source_mode,
        "frames_processed": frame_idx,
        "plates_read": dashboard.plates_read_count,
        "review_count": dashboard.review_count,
        "no_read": dashboard.no_read_count,
        "total_events": len(events),
        "total_ocr_calls": total_ocr_calls,
        "dropped_frames": stream.dropped_frames,
        "reconnect_count": stream.reconnect_count,
        "wall_clock_sec": wall_clock_sec,
        "effective_fps": effective_fps,
        "real_time_capable": real_time_capable,
        "ocr_backend": ocr.backend_name,
        "csv_log": str(csv_path),
        "json_log": str(json_path),
        "geometry_sidecar": str(geometry_sidecar_path) if geometry_sidecar_path else None,
        "timing_json": str(timing_json_path) if timing_json_path else None,
        "output_video": str(output_path) if output_path else None,
    }
    logger.info("Pipeline complete: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Indian ANPR Control Center")
    parser.add_argument("--source", required=True, help="Path to video file, RTSP URL, or camera index (e.g. 0)")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--output", default=None, help="Output dashboard MP4 path")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (quick test)")
    parser.add_argument(
        "--debug-heuristic",
        action="store_true",
        help="Allow debug-only edge-based plate localizer when no plate YOLO model is present",
    )
    parser.add_argument("--device", choices=["cpu", "gpu", "cuda"], default=None, help="Override device (cpu|gpu|cuda)")
    parser.add_argument("--video-id", default=None, help="Opaque video ID for private eval geometry sidecar")
    parser.add_argument("--run-id", default=None, help="Run ID recorded in private eval geometry sidecar")
    parser.add_argument(
        "--geometry-sidecar",
        default=None,
        help="Optional private JSON path for track frame/time/bbox geometry sidecar (for eval/matching.py)",
    )
    parser.add_argument("--warmup-frames", type=int, default=0, help="Frames excluded from steady-state timing stats")
    parser.add_argument("--timing-json", default=None, help="Optional JSON path for per-stage latency & run metadata")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed recorded in timing metadata")
    parser.add_argument("--public-export", action="store_true", help="Enable privacy-safe public export mode")
    parser.add_argument(
        "--authorization-json",
        default=None,
        help="Path to JSON proving analysis_authorized & public_distribution_authorized (required for --public-export)",
    )
    parser.add_argument(
        "--frame-review-complete",
        action="store_true",
        help="Confirm every plate/face (including distant/out-of-zone) was reviewed for public export",
    )
    args = parser.parse_args()

    auth_data = None
    if args.authorization_json:
        auth_data = json.loads(Path(args.authorization_json).read_text(encoding="utf-8"))

    run_pipeline(
        source=args.source,
        config_path=args.config,
        output_path=args.output,
        show=args.show,
        max_frames=args.max_frames,
        debug_heuristic=args.debug_heuristic,
        device=args.device,
        video_id=args.video_id,
        run_id=args.run_id,
        geometry_sidecar_path=args.geometry_sidecar,
        warmup_frames=args.warmup_frames,
        timing_json_path=args.timing_json,
        seed=args.seed,
        public_export=args.public_export,
        authorization=auth_data,
        frame_review_complete=args.frame_review_complete,
    )


if __name__ == "__main__":
    main()
