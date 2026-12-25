# Model Card — Indian ANPR Detectors & OCR

## Overview
- **Plate detector:** Two-class YOLO26 (`plate_one_line`, `plate_two_line`) matrix comparing `yolo26n` and `yolo26s` at `imgsz=640` and `imgsz=960` (`seed=42`).
- **Plate selection rule:** Validation recall on small plates (`width < 60 px`) and speed (FPS / p50 ms) — **not mAP alone**.
- **Vehicle detector:** Compares `yolo11n`, `yolo26n`, and `UVH-26` (14 Indian classes including `Three-wheeler` / auto-rickshaw, `Tempo-traveller`, `LCV`, `Mini-bus`, `Two-wheeler`, `Hatchback`, `Sedan`, `SUV`, `MUV`, `Van`, `Bus`, `Truck`, `Bicycle`, `Other`).
- **Plate assignment:** Strict global 1-to-1 (`assign_plates_to_vehicles`) so one plate box is never given to two vehicles.
- **Two-line OCR routing:** Controlled by plate detector class (`plate_two_line` vs `plate_one_line`), not aspect ratio, when class predictions are available.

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

> Status: **All entries are `not measured`.** No authorized labeled Indian validation/test videos or trained plate/UVH-26 weights have been run yet in this workspace. Replace values only with real outputs from `eval/run_eval.py` and `eval/detector_compare.py`.

## Known Limitations
- Heuristic edge-based plate localizer is debug-only (`--debug-heuristic`) and unsuitable for production evaluation.
- Only authorized footage should be used for training, evaluation, and demos.
- Preprocessing (`denoise`, `CLAHE`, `sharpening`) remains OFF until evaluation shows a measured improvement.
