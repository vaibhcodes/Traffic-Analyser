# Evaluation Protocol

- Keep **validation videos** (`eval/ground_truth/val/`) strictly separate from **test videos** (`eval/ground_truth/test/`).
- **Never tune thresholds** (voting, confidence, aspect ratio, preprocessing flags) on test videos.
- Only use authorized footage for evaluation, labeling, or demos.
- Never commit videos, plate crops, datasets, or logs.

## Current Baseline Status
- Detection (`P/R/F1@0.5`, `mAP50`, `mAP50-95`): **not measured**
- OCR (`exact accuracy`, `CER`, confusion matrix): **not measured**
- End-to-end (`TP/FP/FN`, `P/R/F1`, `REVIEW` rate, ID switches): **not measured**
- Speed (`FPS`, `p50/p95` latency per stage): **not measured**

Reason: no authorized labeled Indian CCTV validation/test videos or trained plate detector/OCR weights are present in this workspace yet.

## Usage
1. Label a video into CSV:
   ```powershell
   python eval/label_ground_truth.py --video path/to/indian_test.mp4 --out eval/ground_truth/test/clip01.csv
   ```
2. Generate evaluation report (`eval/results/<date>_<git-sha>.json` and `.md`):
   ```powershell
   python eval/run_eval.py --split test --gt-csv eval/ground_truth/test/clip01.csv --pred-json outputs/clip01_preds.json
   ```
