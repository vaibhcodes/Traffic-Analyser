# NumberNetra: Indian Number Plate Recognition

**NumberNetra** is a fail-fast Indian number plate recognition pipeline for **authorized CCTV footage and streams**, built with Python 3.11, OpenCV, FastAPI/SQLite, Ultralytics YOLO, BoT-SORT, and PaddleOCR. Supported inputs are authorized local MP4/CCTV recordings, RTSP/RTMP/HTTP streams, and local webcams (with live mode labeled `LIVE` and recorded input labeled `REPLAY`). **Current status:** core engineering, privacy-safe export, evaluation accounting, dashboard rendering, and diagram tooling are implemented and unit-tested (`117 passed`); **all ML accuracy, detection recall, OCR exact-match, and runtime FPS metrics are `not measured`** because no authorized labeled Indian footage, trained weights, or ML runtime packages are installed in this checkout yet.

[![CI](https://github.com/vaibhcodes/number-netra/actions/workflows/ci.yml/badge.svg)](https://github.com/vaibhcodes/number-netra/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

## Architecture Preview

> **Public replay preview pending.** No demo GIF, screenshot gallery, or public MP4 is linked yet because authorized Indian footage, trained checkpoints, `ffmpeg`/`ffprobe`, and frame-by-frame redaction review are still pending. Below is the standalone **runtime architecture diagram** (not model output).

![NumberNetra runtime architecture separating the private SQLite/FastAPI path from the redacted OpenCV video export path](docs/diagrams/runtime-architecture.svg)

All editable Mermaid sources and accessible SVGs: [docs/diagrams/README.md](docs/diagrams/README.md) (`runtime-architecture`, `decision-flow`, `training-eval-flow`).

## Quickstart (Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Verify CLI, linter (including notebooks), and tests
python tools/extract_crops.py --help
ruff check .
pytest -v
```

### Optional ML Runtime & Model Acquisition
Install ML dependencies in your training/inference environment (not installed in the lightweight dev venv):

```powershell
pip install -e ".[ml]"
```

No datasets or weights are auto-downloaded. Before acquiring any public dataset or checkpoint, check its license and manifest:

```powershell
python tools/validate_manifest.py docs/data-manifest.template.json
python tools/preflight.py --config config.yaml --mode full_anpr
```

See [DATA.md](DATA.md) and [docs/data-register.md](docs/data-register.md) for verified first-party source status (`UVH-26`, `IDD` rejected as NC, `Indian_LPR` not publicly distributed, public Indian plate-text dataset gap).

### Capture-Zone Setup, Authorized Replay & Server

```powershell
# 1. Draw monitoring zone for a camera and save to config.yaml
python tools/draw_zone.py --source <authorized_video.mp4> --camera cam01 --config config.yaml

# 2. Run one authorized replay with persistent run_id, timing JSON, and private geometry sidecar
python app.py `
  --source <authorized_video.mp4> `
  --device cpu `
  --run-id replay_01 `
  --video-id cam01_sess01 `
  --geometry-sidecar outputs/private_geom_01.json `
  --timing-json outputs/timing_01.json `
  --output outputs/private_replay_01.mp4

# 3. Optional privacy-safe public export (fails fast without explicit authorization & frame review)
python app.py `
  --source <authorized_video.mp4> `
  --public-export `
  --authorization-json <authorization.json> `
  --frame-review-complete `
  --output outputs/public/safe_replay.mp4

# 4. Launch local SQLite/FastAPI dashboard (binds to 127.0.0.1:8000; header Bearer token required if exposed)
python server.py
```

### Outputs & Deletion Instructions
- Private working outputs live under gitignored `outputs/`: `outputs/events.db`, `outputs/detections.csv`, `outputs/detections.json`, `outputs/crops/` (opaque `{run_id}_{event_id}.jpg` filenames), and optional sidecar/timing JSONs.
- Public export outputs live under gitignored `outputs/public/`.
- Automatic crop/temp cleanup runs on startup of `app.py` and `server.py` (`dashboard.crop_retention_days: 7`). To purge expired SQLite records, call `EventStore.purge_old_events(retention_days)`. To delete all local runtime artifacts immediately:

```powershell
Remove-Item -Recurse -Force outputs\
```

## Final Track Statuses & Precision vs Coverage

Every eligible in-zone track passes through a single shared function (`decide_track_status()` in `src/voting.py`) across live updates, stale closure, and end-of-file flush — **closing a track never relaxes thresholds**, and valid Indian format alone is never a shortcut to `LOCKED`:

- **`LOCKED`** (mint `#34D399`): format-valid Indian plate (`<= 2` edits, raw text preserved), enough distinct quality-gated spaced observations (`>= min_reads_to_lock`), agreement `>= min_agreement`, and consensus score `>= lock_confidence`.
- **`REVIEW`** (amber `#F6BD56`): usable text exists, but format is invalid, evidence is below threshold, or candidate reads conflict. Kept separate from confirmed reads to trade coverage for higher precision.
- **`NO_READ`** (coral `#FB7185`): no usable plate observation recorded for the eligible track.

## Evaluation Results

Latest committed baseline report: [eval/results/2026-12-26_a616f5a.json](eval/results/2026-12-26_a616f5a.json)

- **Date / Commit / Split:** `2026-12-26` / `a616f5a` / `baseline`
- **Dataset size:** `not measured` (no authorized Indian ground-truth CSV provided yet)
- **Hardware:** `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` | GPU: `none` | Python `3.11.9`

| Stage | Metric | Value |
| :--- | :--- | :--- |
| Detection | Precision@0.5 / Recall@0.5 / F1@0.5 / mAP50 / mAP50-95 | `not measured` |
| OCR | Exact-plate accuracy & CER (before / after correction) | `not measured` |
| End-to-End | Precision / Recall / F1 (group bootstrap 95% CI) | `not measured` |
| End-to-End | REVIEW rate / track fragmentations / temporal ID switches | `not measured` |
| Speed | FPS / p50 / p95 latency per stage | `not measured` |
| ONNX | Native equivalence & `tools/benchmark_onnx.py` latency | `not measured` |

*Verified engineering checks in this checkout (Python 3.11.9):* `ruff check .` (`All checks passed!`), `pytest -v` (`117 passed in 5.38s` using mocks/fixtures — not real ML weights).

## Data Provenance, Privacy & Limitations
- **Data governance:** [DATA.md](DATA.md) and [docs/data-register.md](docs/data-register.md).
- **Privacy & public export controls:** [PRIVACY.md](PRIVACY.md). License plates are personal data; public exports require explicit authorization covering both analysis and public distribution, irreversible whole-frame redaction before composition, opaque IDs, and header-only Bearer auth on exposed servers.
- **Limitations:**
  - All ML accuracy, recall, OCR, and throughput figures are **`not measured`** locally.
  - No trained weights, public demo videos, or screenshot galleries are published yet.
  - Heuristic edge-based plate localization is debug-only (`--debug-heuristic`).
  - Preprocessing (`denoise`, `CLAHE`, `sharpening`) defaults to **OFF** until validation ablations show gains.
  - The Python package directory (`src/`) and `pyproject.toml` distribution name await separate rename approval (`docs/numbernetra-progress.md`).

## Documentation Index
- [docs/numbernetra-progress.md](docs/numbernetra-progress.md) — phase-by-phase audit, evidence, and blockers
- [docs/data-register.md](docs/data-register.md) — first-party dataset/checkpoint rights register
- [docs/capture-plan.md](docs/capture-plan.md) — authorized footage collection checklist & templates
- [docs/diagrams/README.md](docs/diagrams/README.md) — editable Mermaid sources & accessible SVGs
- [MODEL_CARD.md](MODEL_CARD.md) · [DATA.md](DATA.md) · [PRIVACY.md](PRIVACY.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

## License
Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE). Frameworks used: Ultralytics YOLO (AGPL-3.0), BoT-SORT, PaddleOCR, FastAPI, OpenCV.
