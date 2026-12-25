"""CLI Runner for the Indian ANPR Control Center.

Usage:
  python app.py --source path/to/indian_cctv.mp4 --output outputs/indian_anpr.mp4
  python app.py --source 0 --show
  python app.py --source path/to/indian_cctv.mp4 --max-frames 300 --output outputs/preview.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

import cv2

from src.config import load_and_validate_config
from src.dashboard import ANPRDashboardRenderer
from src.detector import VehicleAndPlateDetector
from src.ocr_engine import PlateOCREngine
from src.preprocess import estimate_sharpness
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


def save_event_row(
    st: TrackState,
    elapsed_sec: float,
    events: list[dict[str, Any]],
    crops_dir: Path,
    store: EventStore | None = None,
) -> dict[str, Any]:
    crop_path = ""
    if st.best_crop is not None and st.best_crop.size > 0:
        crops_dir.mkdir(parents=True, exist_ok=True)
        fname = f"track_{st.track_id}_{st.voted_text or 'NOREAD'}.jpg"
        fpath = crops_dir / fname
        cv2.imwrite(str(fpath), st.best_crop)
        crop_path = str(fpath)

    is_valid_indian = st.status == "LOCKED" and st.format_type != "UNKNOWN" and bool(st.voted_text)
    row = {
        "track_id": st.track_id,
        "vehicle_type": st.vehicle_type,
        "status": st.status,
        "plate_text": st.voted_text or "NO_READ",
        "plate_formatted": st.voted_formatted or "NO READ",
        "plate_category": st.plate_category,
        "format_type": st.format_type,
        "is_valid_indian": is_valid_indian,
        "confidence": round(float(st.voted_confidence), 4),
        "reads": len(st.observations),
        "timestamp_sec": round(float(elapsed_sec), 2),
        "crop_path": crop_path,
    }
    events.append(row)
    if store is not None:
        store.insert_event(row)
    return row


def run_pipeline(
    source: str,
    config_path: str = "config.yaml",
    output_path: str | None = None,
    show: bool = False,
    max_frames: int | None = None,
    debug_heuristic: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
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

    live = is_live_source(source)
    stream = ResilientVideoCapture(source)
    fps = stream.fps
    writer = None
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_p), fourcc, fps, (dashboard.width, dashboard.height))

    crops_dir = Path(d_cfg.get("save_crops_dir", "outputs/crops"))
    cleanup_old_crops(crops_dir, float(d_cfg.get("crop_retention_days", 7)))
    store = EventStore(d_cfg.get("sqlite_db", "outputs/events.db"))
    events: list[dict[str, Any]] = []
    ocr_calls_per_track: dict[int, int] = {}
    frame_idx = 0

    try:
        while True:
            ok, frame = stream.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break

            elapsed_sec = frame_idx / fps
            zone_rect = compute_zone_rect_px(frame.shape, z_cfg["rect"])
            vehicles = detector.detect_and_track_vehicles(frame)

            in_zone_vehicles = []
            for v in vehicles:
                v.in_zone = (not z_cfg.get("enabled", True)) or vehicle_in_zone(
                    v.bbox,
                    zone_rect,
                    float(z_cfg.get("min_vehicle_overlap", 0.15)),
                )
                voter.touch_track(v.track_id, v.label, frame_idx, v.in_zone)
                if v.in_zone:
                    in_zone_vehicles.append(v)

            assigned_plates = detector.detect_and_assign_plates(frame, in_zone_vehicles)
            for v in in_zone_vehicles:
                plate_det = assigned_plates.get(v.track_id)
                if plate_det is not None:
                    px1, py1, px2, py2 = plate_det.bbox
                    crop = frame[py1:py2, px1:px2]
                    # OCR only the best few crops per track
                    used_calls = ocr_calls_per_track.get(v.track_id, 0)
                    sharp = estimate_sharpness(crop)
                    if used_calls >= max_ocr_crops and sharp <= 0.0:
                        continue
                    if used_calls >= max_ocr_crops:
                        cur_st = voter.tracks.get(v.track_id)
                        est_score = (plate_det.conf * 0.7) + (min(sharp, 400.0) / 400.0) * 0.3
                        if cur_st and est_score <= cur_st.best_crop_score + voter.better_crop_margin:
                            continue
                    ocr_calls_per_track[v.track_id] = used_calls + 1
                    text, conf = ocr.read_plate(crop, plate_class=plate_det.cls_name)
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

            for closed in voter.finalize_stale_tracks(frame_idx):
                dashboard.record_closed_track(closed, elapsed_sec)
                save_event_row(closed, elapsed_sec, events, crops_dir, store=store)
                ocr_calls_per_track.pop(closed.track_id, None)

            in_zone_count = voter.active_in_zone_count(frame_idx)
            dash_frame = dashboard.render(
                frame=frame,
                vehicles=vehicles,
                tracks=voter.tracks,
                zone_rect_px=zone_rect,
                in_zone_count=in_zone_count,
                elapsed_sec=elapsed_sec,
                draw_all_vehicles=bool(d_cfg.get("draw_all_vehicles", True)),
                show_track_id=bool(d_cfg.get("show_track_id", False)),
                is_live=live,
            )

            if writer is not None:
                writer.write(dash_frame)
            if show:
                cv2.imshow("Indian ANPR Control Center", dash_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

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

    # Flush remaining open in-zone tracks at end of video (writes to SQLite immediately too)
    final_elapsed = frame_idx / max(fps, 1.0)
    for st in list(voter.tracks.values()):
        if not st.logged and st.ever_in_zone:
            if st.observations:
                voter._recompute_vote(st, frame_idx, closing=True)
            else:
                st.status = "NO_READ"
            st.logged = True
            dashboard.record_closed_track(st, final_elapsed)
            save_event_row(st, final_elapsed, events, crops_dir, store=store)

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

    summary = {
        "frames_processed": frame_idx,
        "plates_read": dashboard.plates_read_count,
        "no_read": dashboard.no_read_count,
        "total_events": len(events),
        "ocr_backend": ocr.backend_name,
        "csv_log": str(csv_path),
        "json_log": str(json_path),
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
    args = parser.parse_args()

    run_pipeline(
        source=args.source,
        config_path=args.config,
        output_path=args.output,
        show=args.show,
        max_frames=args.max_frames,
        debug_heuristic=args.debug_heuristic,
        device=args.device,
    )


if __name__ == "__main__":
    main()
