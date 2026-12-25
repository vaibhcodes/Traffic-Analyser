"""CLI Runner for the Indian ANPR Control Center.

Usage:
  python app.py --source assets/source_video.mp4 --output outputs/demo_indian_anpr.mp4
  python app.py --source 0 --show
  python app.py --source assets/source_video.mp4 --max-frames 300 --output outputs/preview.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.dashboard import ANPRDashboardRenderer
from src.detector import VehicleAndPlateDetector
from src.ocr_engine import PlateOCREngine
from src.voting import MultiFrameVoter, TrackState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("indian_anpr")


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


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
) -> None:
    crop_path = ""
    if st.best_crop is not None and st.best_crop.size > 0:
        crops_dir.mkdir(parents=True, exist_ok=True)
        fname = f"track_{st.track_id}_{st.voted_text or 'NOREAD'}.jpg"
        fpath = crops_dir / fname
        cv2.imwrite(str(fpath), st.best_crop)
        crop_path = str(fpath)

    events.append(
        {
            "track_id": st.track_id,
            "vehicle_type": st.vehicle_type,
            "status": st.status,
            "plate_text": st.voted_text or "NO_READ",
            "plate_formatted": st.voted_formatted or "NO READ",
            "plate_category": st.plate_category,
            "format_type": st.format_type,
            "confidence": round(float(st.voted_confidence), 4),
            "reads": len(st.observations),
            "timestamp_sec": round(float(elapsed_sec), 2),
            "crop_path": crop_path,
        }
    )


def run_pipeline(
    source: str,
    config_path: str = "config.yaml",
    output_path: str | None = None,
    show: bool = False,
    max_frames: int | None = None,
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
        vehicle_classes=m_cfg["vehicle_classes"],
        vehicle_conf=m_cfg["vehicle_conf"],
        vehicle_iou=m_cfg["vehicle_iou"],
        tracker_cfg=t_cfg["tracker_cfg"],
        plate_model_path=m_cfg.get("plate_model"),
        plate_conf=m_cfg["plate_conf"],
        plate_min_width=m_cfg["plate_min_width"],
        plate_min_height=m_cfg["plate_min_height"],
    )

    ocr = PlateOCREngine(
        backend=m_cfg.get("ocr_backend", "auto"),
        paddle_rec_model_dir=m_cfg.get("paddle_rec_model_dir", "models/indian_plate_rec"),
        paddle_lang=m_cfg.get("paddle_lang", "en"),
        use_gpu=bool(m_cfg.get("use_gpu", False)),
        target_height=int(p_cfg.get("target_height", 64)),
        apply_denoise=bool(p_cfg.get("apply_denoise", True)),
        apply_clahe=bool(p_cfg.get("apply_clahe", True)),
        apply_sharpen=bool(p_cfg.get("apply_sharpen", True)),
        split_two_line=bool(p_cfg.get("split_two_line", True)),
        two_line_aspect_ratio=float(p_cfg.get("two_line_aspect_ratio", 0.58)),
    )

    voter = MultiFrameVoter(
        min_reads_to_lock=int(v_cfg["min_reads_to_lock"]),
        lock_confidence=float(v_cfg["lock_confidence"]),
        min_ocr_confidence=float(v_cfg["min_ocr_confidence"]),
        valid_format_bonus=float(v_cfg["valid_format_bonus"]),
        missing_frames_to_close=int(v_cfg["missing_frames_to_close"]),
        max_history_per_track=int(v_cfg["max_history_per_track"]),
    )

    dashboard = ANPRDashboardRenderer(
        width=int(d_cfg["width"]),
        height=int(d_cfg["height"]),
        sidebar_width=int(d_cfg["sidebar_width"]),
        engine_label=ocr.engine_label,
        max_recent_items=int(v_cfg.get("max_recent_items", 5)),
    )

    cap_src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_p), fourcc, fps, (dashboard.width, dashboard.height))

    crops_dir = Path(d_cfg.get("save_crops_dir", "outputs/crops"))
    events: list[dict[str, Any]] = []
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break

            elapsed_sec = frame_idx / fps
            zone_rect = compute_zone_rect_px(frame.shape, z_cfg["rect"])
            vehicles = detector.detect_and_track_vehicles(frame)

            for v in vehicles:
                v.in_zone = (not z_cfg.get("enabled", True)) or vehicle_in_zone(
                    v.bbox,
                    zone_rect,
                    float(z_cfg.get("min_vehicle_overlap", 0.15)),
                )
                st = voter.touch_track(v.track_id, v.label, frame_idx, v.in_zone)

                if v.in_zone and st.status != "LOCKED":
                    plate_det = detector.detect_plate_in_vehicle(frame, v.bbox)
                    if plate_det is not None:
                        px1, py1, px2, py2 = plate_det.bbox
                        crop = frame[py1:py2, px1:px2]
                        text, conf = ocr.read_plate(crop)
                        st = voter.add_observation(
                            track_id=v.track_id,
                            vehicle_type=v.label,
                            frame_idx=frame_idx,
                            raw_text=text,
                            confidence=conf,
                            crop=crop,
                        )
                        dashboard.update_spotlight(st)

            for closed in voter.finalize_stale_tracks(frame_idx):
                dashboard.record_closed_track(closed, elapsed_sec)
                save_event_row(closed, elapsed_sec, events, crops_dir)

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
            )

            if writer is not None:
                writer.write(dash_frame)
            if show:
                cv2.imshow("Indian ANPR Control Center", dash_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if frame_idx % 60 == 0:
                logger.info(
                    "Processed %d frames | read=%d no_read=%d in_zone=%d",
                    frame_idx,
                    dashboard.plates_read_count,
                    dashboard.no_read_count,
                    in_zone_count,
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    # Flush remaining open in-zone tracks at end of video
    final_elapsed = frame_idx / max(fps, 1.0)
    for st in voter.tracks.values():
        if not st.logged and st.ever_in_zone:
            st.status = "LOCKED" if st.voted_text else "NO_READ"
            st.logged = True
            dashboard.record_closed_track(st, final_elapsed)
            save_event_row(st, final_elapsed, events, crops_dir)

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
    args = parser.parse_args()

    run_pipeline(
        source=args.source,
        config_path=args.config,
        output_path=args.output,
        show=args.show,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
