# Indian ANPR Control Center

Fail-fast Indian number plate recognition pipeline combining YOLO vehicle/plate detection, BoT-SORT tracking, Indian RTO/BH format validation, multi-frame edit-distance voting, and a live SQLite dashboard.

[![CI](https://github.com/vaibhcodes/Traffic-Analyser/actions/workflows/ci.yml/badge.svg)](https://github.com/vaibhcodes/Traffic-Analyser/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

## Demo GIF
> **Pending authorized footage.** No demo GIF is included yet. A demo GIF will be added from user-recorded or explicitly permitted Indian footage with **other people's plates blurred**.

## Architecture

```mermaid
flowchart LR
    A["Video / RTSP / Webcam<br/>(ResilientVideoCapture)"] --> B["Vehicle Detection & BoT-SORT<br/>(YOLO11 / YOLO26 / UVH-26)"]
    B --> C["Monitoring Zone Filter<br/>(config.yaml per camera)"]
    C --> D["2-Class Plate Detector<br/>(plate_one_line / plate_two_line)"]
    D --> E["1-to-1 Assignment<br/>(assign_plates_to_vehicles)"]
    E --> F["Best-Crop Gate & Optional<br/>Preprocess (OFF by default)"]
    F --> G["OCR Engine (Fail-Fast)<br/>PaddleOCR TextRecognition"]
    G --> H["Indian Plate Validator<br/>(36 RTOs, Delhi, BH, <=2 edits)"]
    H --> I["Multi-Frame Voter<br/>(Edit-Dist Align, LOCKED/REVIEW)"]
    I --> J["SQLite Store (WAL)<br/>+ Crop Retention"]
    I --> K["OpenCV Control Center<br/>(LIVE/FILE, IND if validated)"]
    J --> L["FastAPI Dashboard<br/>(localhost + Token if exposed)"]
```

## Quickstart (Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Verify CLI, linter, and test suite
python tools/extract_crops.py --help
ruff check --exclude "*.ipynb" .
pytest -v
```

For full ML runtime (`ultralytics`, `lapx`, `paddlepaddle`, `paddleocr>=3`), install the optional extra in your ML environment:

```powershell
pip install -e ".[ml]"
```

### Run Pipeline & Live Server
```powershell
# Draw monitoring zone for a camera and save to config.yaml
python tools/draw_zone.py --source path/to/indian_cctv.mp4 --camera cam01 --config config.yaml

# Run end-to-end pipeline (writes closed tracks immediately to SQLite)
python app.py --source path/to/indian_cctv.mp4 --device cpu --output outputs/indian_anpr.mp4

# Launch live dashboard (binds to 127.0.0.1:8000; set ANPR_API_TOKEN to expose beyond localhost)
python server.py
```

### Docker (CPU or GPU)
```powershell
docker build --build-arg DEVICE=cpu -t indian-anpr:cpu .
docker build --build-arg DEVICE=gpu -t indian-anpr:gpu .
```

## Evaluation Results

Generated directly from [eval/results/2026-12-26_a616f5a.json](eval/results/2026-12-26_a616f5a.json):

- **Date / Commit / Split:** `2026-12-26` / `a616f5a` / `baseline`
- **Dataset size:** `not measured` (no authorized Indian ground-truth CSV provided yet)
- **Hardware:** `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` | GPU: `none` | Python `3.11.9`

| Stage | Metric | Value |
| :--- | :--- | :--- |
| Detection | Precision@0.5 / Recall@0.5 / F1@0.5 | `not measured` |
| Detection | mAP50 / mAP50-95 | `not measured` |
| OCR | Exact-plate accuracy (before / after correction) | `not measured` |
| OCR | CER (before / after correction) | `not measured` |
| End-to-End | Precision / Recall / F1 (95% CI) | `not measured` |
| End-to-End | REVIEW rate / ID switches | `not measured` |
| Speed | FPS / p50 / p95 latency per stage | `not measured` |
| ONNX | `tools/benchmark_onnx.py` latency | `not measured` |

*Automated checks verified locally on Python 3.11.9:* `pytest -v` (`40 passed in 2.67s`), `ruff check --exclude "*.ipynb" .` (`All checks passed!`).

## Privacy & Governance
License plates are personal data. See [PRIVACY.md](PRIVACY.md) for purpose limitation, automatic crop deletion (`crop_retention_days: 7`), localhost default + token auth, and demo blurring rules. See [DATA.md](DATA.md), [MODEL_CARD.md](MODEL_CARD.md), and [CONTRIBUTING.md](CONTRIBUTING.md).

## Open-Source Components
- **Indian vehicle class taxonomy:** Official 14-class taxonomy from IISc AIM's **UVH-26** dataset (documented in [DATA.md](DATA.md); weights not yet downloaded).
- **Frameworks:** Ultralytics YOLO (AGPL-3.0), BoT-SORT tracker, PaddleOCR, FastAPI, OpenCV.

## Known Limitations
- All ML accuracy, recall, mAP, and FPS numbers are currently **`not measured`** — no authorized labeled Indian CCTV dataset or trained weights are present in this workspace.
- No trained weights are published as GitHub release assets yet (publish only after verifying underlying dataset licenses allow redistribution).
- Heuristic edge-based plate localizer is debug-only (`--debug-heuristic`) and disabled by default.
- Preprocessing (`denoise`, `CLAHE`, `sharpening`) is OFF by default until validation ablations prove gains.

## Roadmap
- Label authorized Indian validation & frozen test videos (`tools/extract_crops.py`, `tools/label_crops.py`, `eval/label_ground_truth.py`).
- Train and compare two-class `yolo26n` / `yolo26s` (`640`/`960`) and `yolo11n` / `yolo26n` / `UVH-26` vehicle detectors via [training/train_detectors.ipynb](training/train_detectors.ipynb).
- Compare `PP-OCRv5_mobile_rec`, `en_PP-OCRv5_mobile_rec`, and `PP-OCRv6_small_rec` via [training/train_indian_paddleocr.ipynb](training/train_indian_paddleocr.ipynb) and tune lock threshold on validation PR curve (`precision >= 0.95`).
- Run frozen test evaluation once and update this table and [MODEL_CARD.md](MODEL_CARD.md).
- Add ONNX export latency comparison and authorized blurred demo GIF.

## License
Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).
