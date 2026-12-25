# Indian ANPR Control Center

End-to-end **Indian Number Plate Recognition (ANPR)** system designed for blurry CCTV footage — featuring full-frame YOLO vehicle detection, **BoT-SORT** multi-object tracking, a user-defined monitoring zone, **PP-OCRv5 mobile** custom OCR integration, confidence-weighted multi-frame voting, Indian RTO/BH format validation, and a live dark-mode **ANPR Control Center** dashboard.

## Architecture

```text
CCTV Video / RTSP / Webcam
   │
   ▼
Full-Frame Vehicle Detection (YOLO11n) + Tracking (BoT-SORT)
   │
   ▼
Monitoring Zone Filter (reads only closest, clearest vehicles)
   │
   ▼
Plate Localizer (Custom YOLO plate model OR OpenCV morphological fallback)
   │
   ▼
Blurry CCTV Crop Enhancer (Upscale + Bilateral + CLAHE + Unsharp + Two-Line Split)
   │
   ▼
OCR Engine (Custom PaddleOCR PP-OCRv5 mobile / EasyOCR fallback)
   │
   ▼
Indian Plate Validator & Confusion Corrector (36 RTOs, BH series, 0/O, 5/S, 8/B, M4→MH)
   │
   ▼
Confidence-Weighted + Character-Position Consensus Voting (READING '?' → LOCKED)
   │
   ▼
ANPR Control Center Dashboard (1920×1080 MP4/Window + FastAPI Web Log + CSV/JSON)
```

## Key Indian Plate Features

- **All 36 State/UT RTO codes** (including legacy `OR`/`UA` and Telangana `TS`/`TG`).
- **Multiple Indian formats:** Standard MoRTH/HSRP (`MH12DE1433`, `DL01AB1234`), **Bharat Series** (`22BH1234AA`), Temporary (`T0524MH1234A`), Diplomatic (`CD`/`CC`/`UN`).
- **Position-aware OCR error correction:** automatically fixes `0/O/D/Q`, `1/I/L/T`, `2/Z`, `4/A`, `5/S`, `6/G`, `8/B` based on whether each character belongs in a letter or digit slot, plus 1-edit fuzzy state-code recovery (`M4→MH`, `0D→OD`).
- **Two-line (stacked) Indian plate support:** detects tall aspect ratios (motorcycles, auto-rickshaws, trucks) and splits top/bottom halves for OCR.
- **Plate category classification from HSV color:** Private (White), Commercial (Yellow), EV (Green), Rental (Black), Temporary (Red) — rendered with authentic `IND` HSRP styling in the dashboard.

## Project Structure

```text
d:\Traffic Analyser\
├── app.py                              # CLI video/stream runner + MP4/CSV/JSON exporter
├── server.py                           # FastAPI live web dashboard for detection logs
├── config.yaml                         # Central config (models, zone, voting, dashboard)
├── requirements.txt                    # Dependencies
├── src/
│   ├── indian_plates.py                # RTO/BH validator & OCR confusion corrector
│   ├── preprocess.py                   # Blur enhancement, two-line split, color classifier
│   ├── ocr_engine.py                   # PaddleOCR PP-OCRv5 / EasyOCR modular wrapper
│   ├── detector.py                     # YOLO + BoT-SORT tracker + plate localizer
│   ├── voting.py                       # Multi-frame & char-position consensus voting
│   └── dashboard.py                    # 1920×1080 dark-mode ANPR Control Center renderer
├── tools/
│   └── extract_crops.py                # Extract Indian plate crops from CCTV for labeling
├── training/
│   ├── prepare_dataset.py              # Leak-free plate-grouped split + blur augmentation
│   └── train_indian_paddleocr.ipynb    # Kaggle GPU fine-tuning notebook (PP-OCRv5 mobile)
└── tests/
    └── test_indian_anpr.py             # Unit tests for Indian plate rules & voting
```

## Quickstart

### 1. Run Unit Tests
```powershell
python -m pytest tests/test_indian_anpr.py -v
```

### 2. Process a Video into the ANPR Control Center Dashboard
```powershell
python app.py --source assets/source_video.mp4 --output outputs/demo_indian_anpr.mp4
```
For a quick preview (first 200 frames):
```powershell
python app.py --source assets/source_video.mp4 --max-frames 200 --output outputs/preview.mp4
```

### 3. Launch the Live Web Detection Log Dashboard
```powershell
python server.py
```
Open `http://localhost:8000` in your browser.

### 4. Fine-Tune PaddleOCR on Your Own Indian Plate Crops (Kaggle T4 GPU)
1. Extract crops from Indian CCTV videos:
   ```powershell
   python tools/extract_crops.py --source path/to/indian_cctv.mp4 --out datasets/indian_ocr/crops --step 5
   ```
2. Label `datasets/indian_ocr/labels.txt` (`filename.jpg<TAB>MH12DE1433`).
3. Prepare leak-free train/val splits with CCTV blur augmentation:
   ```powershell
   python training/prepare_dataset.py --data-dir datasets/indian_ocr --out-dir datasets/indian_ocr/prepared --augment 2
   ```
4. Upload to Kaggle and run `training/train_indian_paddleocr.ipynb` on a T4 GPU.
5. Download the exported `inference/indian_plate_rec/` folder into `models/indian_plate_rec/` in this workspace.
6. Install `paddlepaddle` and `paddleocr>=3.0` (recommended Python 3.10–3.12 env) or `easyocr` — `src/ocr_engine.py` automatically detects and loads it!

## Note on Source Video
The downloaded reference video (`assets/source_video.mp4`) is the demo screen recording from the LinkedIn post showing the Control Center layout with non-Indian plates. Replace it with any Indian traffic CCTV footage to run full Indian plate recognition once an OCR backend (`paddleocr` or `easyocr`) is installed.
