# Model Card — NumberNetra Detectors & OCR

## Overview
- **Product:** NumberNetra — Indian Number Plate Recognition for authorized CCTV footage.
- **Plate detector:** Two-class YOLO26 (`plate_one_line`, `plate_two_line`) matrix comparing `yolo26n` and `yolo26s` at `imgsz=640` and `imgsz=960` (`seed=42`).
- **Plate selection rule:** Validation recall on small plates (`<48 px`, `48–59 px`, `60–99 px`, `100–149 px`, `150+ px`, before/after size gates + separate height failures) and speed — **not mAP alone**.
- **Vehicle detector:** Compares COCO baseline (`yolo11n` / `yolo26n`) with approved `UVH-26` checkpoints (14 Indian classes; COCO `[2,3,5,7]` filter is blocked on UVH-26 metadata).
- **Plate assignment:** Strict global 1-to-1 with NMS dedup (`assign_plates_to_vehicles`) so one plate box is never given to two vehicles.
- **Two-line OCR routing:** Controlled by detector layout class (`plate_two_line` vs `plate_one_line`) when available.
- **OCR candidates:** `PP-OCRv5_mobile_rec`, `en_PP-OCRv5_mobile_rec`, and `PP-OCRv6_small_rec` (only if official compatible configs/weights are confirmed in installed PaddleOCR).

## Before / After Evaluation Table (Validation & Test)
| Model | Task | imgsz | Mode | Small-Plate Recall | mAP50 | mAP50-95 | FPS | p50 (ms) | p95 (ms) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolo26n` | `plate` | `640` | `full_frame` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` |
| `yolo26n` | `plate` | `960` | `full_frame` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` |
| `yolo26s` | `plate` | `640` | `full_frame` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` |
| `yolo26s` | `plate` | `960` | `full_frame` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` |
| `yolo26n` | `plate` | `640` | `per_vehicle` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` |
| `yolo11n` | `vehicle` | `640` | `-` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` |
| `yolo26n` | `vehicle` | `640` | `-` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` |
| `uvh26` | `vehicle` | `640` | `-` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` | `not measured` |

> **Status:** All entries are **`not measured`**. No custom-trained weights, authorized labeled Indian validation/test videos, or ML runtime packages are present in this checkout yet. Populate values only with real outputs from `eval/run_eval.py` and `eval/detector_compare.py`.

## Known Limitations
- Heuristic edge-based plate localization is debug-only (`--debug-heuristic`) and unsuitable for benchmarks.
- Preprocessing (`denoise`, `CLAHE`, `sharpening`) remains OFF until validation ablations prove gains.
- Do not claim live throughput or custom-trained accuracy from config defaults, synthetic plates, or unrun notebooks.
