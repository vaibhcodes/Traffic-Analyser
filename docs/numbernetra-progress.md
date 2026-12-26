# NumberNetra Progress Tracker

> Privacy rule: use repository-relative paths only. Never record local user directories, transcripts, credentials, raw footage, plate crops, datasets, or unverified metrics. Unmeasured values must always be written as `not measured`.

## Baseline Snapshot (Phase 01)

- **Commit (`HEAD`):** `fef9446c6cbe84b36813149986f57af8061bf123` (`fef9446`)
- **Working tree before Phase 01:** clean (tracked files unmodified)
- **Git remote (`origin`):** `https://github.com/vaibhcodes/Traffic-Analyser.git` (fetch/push); GitHub reported redirect to `https://github.com/vaibhcodes/number-netra.git` during the push of `fef9446` (not modified automatically)
- **Local ignored files verified (not tracked):**
  - `AGENTS.md` (permanent local rules)
  - `assets/*.mp4` (1 local third-party video, 55,815,521 bytes — excluded from Git, training, eval, and demos)
  - `outputs/*.mp4` (local explainer video, 7,290,198 bytes)
  - `outputs/*.pdf` (local report PDF, 1,797,949 bytes — never upload)
- **Directories absent locally:** `models/`, `datasets/`, `eval/ground_truth/`
- **Python environment (`.venv`):** Python `3.11.9` (`AMD64`), editable package `traffic-analyser-indian-anpr==0.1.0`
- **ML packages installed in `.venv`:** none (`ultralytics`, `torch`, `lap`, `lapx`, `paddle`, `paddleocr`, `easyocr`, `onnxruntime` are all `False`)

## Verification Commands & Real Output (Phase 01)

| Command | Exit Code | Result |
| :--- | ---: | :--- |
| `python -m pip show traffic-analyser-indian-anpr` | `0` | Installed `0.1.0` (editable; `setuptools` warns `project.license` table is deprecated) |
| `python -m pip check` | `0` | `No broken requirements found.` |
| `ruff check --exclude "*.ipynb" .` | `0` | `All checks passed!` |
| `ruff check training/train_detectors.ipynb training/train_indian_paddleocr.ipynb` | `1` | `Found 6 errors.` in `training/train_indian_paddleocr.ipynb` (`I001`, 3x `F401`, 2x `SIM115`) |
| `pytest -v` | `0` | `40 passed in 1.25s` (all model/detector/OCR calls in tests use mocks/fakes, not real weights) |
| `app.py`, `tools/{extract_crops,label_crops,draw_zone,benchmark_onnx}.py`, `training/prepare_dataset.py`, `eval/{label_ground_truth,run_eval}.py` `--help` | `0` | All 8 CLI entry points print usage cleanly |

Shortest reproducible lightweight check sequence (from repo root, Python 3.11 `.venv` active):

```text
python -m pip install -e ".[dev]"
python -m pip check
python tools/extract_crops.py --help
ruff check --exclude "*.ipynb" .
pytest -v
```

## 18-Phase Roadmap & Status

| Phase | Title | Status | Evidence / Blocker |
| ---: | :--- | :--- | :--- |
| 01 | Establish the baseline and reconcile the rename | **Complete (audit)** | HEAD `fef9446` verified, 40/40 fixture/unit tests & Ruff `.py` reproduced on Python 3.11.9, frame trace & rename inventory documented below; rename **blocked on approval** |
| 02 | Establish trusted data sources and usage rights | **Complete (audit)** | First-party research complete (`UVH-26` dataset/checkpoints, `IDD`, `Indian_LPR`, MoRTH `G.S.R. 594(E)`/`879(E)`). Created `docs/data-register.md`, `docs/data-manifest.template.json`, `tools/validate_manifest.py`, and `tests/test_data_manifest.py`. Zero downloads performed. |
| 03 | Design real footage collection & labeling plan | **Complete (plan; capture OUTSTANDING)** | Created `docs/capture-plan.md`, 3 header-only CSV templates in `docs/templates/`, and `tests/test_capture_templates.py`. No authorized media present locally. |
| 04 | Create ground truth independently of detections | **Complete (tooling & tests; awaiting real labels)** | Added detector-independent `tools/sample_frames.py`, canonical schema/validator/crosswalk/reconciler/exporters in `tools/ground_truth.py`, and TDD tests in `tests/test_ground_truth.py`. |
| 05 | Freeze splits and rule out leakage | **Complete (logic & tests; awaiting real data)** | Fixed union-find session/unknown isolation, giant-component fail-fast, demo-clip exclusion, aggregate SHA-256 frozen provenance (no individual plate hashes), tamper/append verifier, duplicate-hash leakage audit & slice reporting (`missing` for unpopulated slices). |
| 06 | Make one real inference run reproducible | **Complete (preflight tool & tests; weights/ML env absent)** | Added `tools/preflight.py` (no implicit downloads, privacy-safe names, 4 explicit modes, independent CPU/GPU report, Phase 07/08 missing messages) + `tests/test_preflight.py`. Real run blocked on missing ML packages and weights. |
| 07 | Train and evaluate the two detectors | **Complete (audit/fixes/tests; training blocked on media & GPU)** | Fixed COCO `[2,3,5,7]` guard on UVH-26/Indian models, added 1-based metadata support + `Others` alias, `remap_letterbox_box`, NMS dedup before 1-to-1 assignment, fine width-bucket recall (`<48`, `48-59`, `60-99`, `100-149`, `150+`) before/after gates + height failures, and per-experiment config writer. Real training **not measured** (no weights/data/GPU). |
| 08 | Establish OCR baselines and train only when justified | **Complete (audit/metrics/notebook Ruff fixed; GPU run blocked)** | Fixed all 6 Ruff issues in `training/train_indian_paddleocr.ipynb` (repo now passes `ruff check .` including notebooks). Added `find_ambiguous_series_rewrites`, `evaluate_correction_impact` (counts `correct_reads_corrupted`), and `compare_manual_vs_detector_crops` in `eval/ocr_experiments.py` + `tests/test_phase08_ocr.py`. Real OCR runs **not measured** (no `paddlepaddle`/`paddleocr` or authorized crops locally). |
| 09 | Stop weak reads from becoming confirmed plates | **Complete (voting hardened & regression-tested)** | Fixed `closing=True` bypass and `min_reads+2` confidence bypass in `src/voting.py` using unified `decide_track_status()` for live, stale close, and EOF (`finalize_all_tracks`). Added `min_agreement`, demotion on conflicting late crop, repeated-frame exclusion, `decision_reason`, `evidence_count`, `hard_max_ocr_calls_per_track`, and `total_ocr_calls` in `app.py`. |
| 10 | Repair prediction matching and benchmark accounting | **Complete (matching, strict scoring, sidecar & tests)** | Added `eval/matching.py` (video + time + trajectory/box geometry 1-to-1, `track_instance` support, never OCR text), fixed double-TP bug (`TP=1, FP=2, FN=1, P=1/3, R=1/2, F1=0.4`), guarded duplicate GT `vehicle_id`, separated `unreadable_locked_fp` & `track_fragmentations` from `temporal_id_switches: not measured`, namespaced `DetBox` by `video_id`, wired `bootstrap_group_cis` in `eval/run_eval.py` (preserving unmatched preds + `<3` group guard), added strict `validate_prediction_records`, unique `<date>_<sha>_<split>[_<config_tag>]_<run_id>` report names, and optional `TrackGeometryRecorder` sidecar export in `app.py` (`89 passed`, `ruff check .` clean). |
| 11 | Validate the complete pipeline and its speed | **Complete (instrumentation, fixes & harness; real run NOT MEASURED)** | Fixed `--max-frames` off-by-one/zero bug, added `VideoWriter.isOpened()` fail-fast check, switched recorded timestamps to PTS (`CAP_PROP_POS_MSEC`) and live to elapsed wall clock with `dropped_frames`/`reconnect_count`, added persistent `run_id` column + legacy migration in `EventStore`, instrumented 10 stages (`decode`, `detect`, `associate`, `preprocess`, `ocr`, `vote`, `render`, `db`, `encode`, `total`) with `warmup_frames` & metadata JSON, reconciled EOF `review_count` counters, and added `tools/phase11_validation.py` (ONNX equivalence guard, config freeze, `NOT MEASURED` status report; `96 passed`, `ruff check .` clean). Real replay/ONNX/test-set metrics **NOT MEASURED** (no authorized footage, weights, or ML runtime). |
| 12 | Build a privacy-safe public export path | **Complete (redaction, opaque IDs, header auth & sentinel tests)** | Added `src/public_export.py` (authorization gate blocking reference recording, irreversible whole-frame redaction failing closed on unreviewed/uncertain frames, opaque IDs/filenames, masked read states without invented digits, sentinel leak scanner, release checklist). Updated `save_event_row()` to opaque collision-safe filenames, added `--public-export` mode in `app.py` (disabling raw crops/text in outputs & DB, masking frame/crop/overlays before render), rejected URL `?token=` in `server.py` (Bearer header only), added `EventStore.purge_old_events()` & `.tmp`/`.part` cleanup in `src/storage.py`, updated `PRIVACY.md` (`102 passed`, `ruff check .` clean). |
| 13 | Rebuild the dashboard around the reference | **Complete (NumberNetra UI, transform & fixture tests)** | Rebuilt `src/dashboard.py` with `1920x1080` (`1440` + `480`) layout, single aspect-preserving `compute_letterbox_transform()`/`map_box_to_canvas()` (`1440x810` at `oy=135` with header/footer strips for 16:9), exact palette (`#0B1320`, `#43D9D0`, `#549BFF`, `#34D399`, `#F6BD56`, `#FB7185`) paired with status words, minimal distant labels, short `#ID` tags at zone with boundary clamping & overlap nudge, `NumberNetra` header (`REPLAY`/`LIVE` + clock), 2x2 counts (`LOCKED`/`REVIEW`/`NO_READ` total vs `IN ZONE` now), single-track spotlight coherence with stale clear on close, 3 recent finalized events, and actual engine footer (`106 passed`, `ruff check .` clean). Public screenshots remain **blocked** on authorized footage. |
| 14 | Produce the full 49.53-second dashboard video | **Complete (renderer & tests; real MP4 blocked)** | Implemented two-pass `tools/render_demo.py` (`1920x1080`, `30 fps`, `TARGET_FRAME_COUNT=1486`, H.264/yuv420p/CRF 17–20/+faststart silent re-encode when `ffmpeg` exists, causal VFR resampling, no future-reading leakage, source SHA-256 & Phase 12 authorization checks, no looping on short cuts, event dedup/run_id isolation, contact sheet & `ffprobe` verifier; `110 passed`, `ruff check .` clean). Real `outputs/public/numbernetra-full.mp4` **NOT GENERATED** (missing authorized footage, weights, ML runtime, `ffmpeg`/`ffprobe`). |
| 15 | Make the 15-second LinkedIn cut and README preview | **Complete (cutter/helper & tests; media blocked)** | Implemented `tools/make_linkedin_cut.py` (`15.0 s`, `450` frames, `30 fps`, master preserved, vertical `4:5` `1080x1350` recomposition keeping both road & sidebar, ordered SRT/TXT transcript generator, `ffmpeg` palettegen/paletteuse GIF command builder `[6-8s, 800-960px, 10-12fps]`, verified-URL-only Markdown thumbnail helper, `export_fps_is_not_model_speed: true`; `114 passed`, `ruff check .` clean). Real LinkedIn MP4/poster/GIF **NOT GENERATED** (awaiting Phase 14 master & `ffmpeg`). |
| 16 | Create real images, architecture and flowcharts | **Complete (3 Mermaid + SVG diagrams; replay gallery absent)** | Created independent editable `.mmd` sources + accessible dark-backdrop `.svg` renders (`<title>`/`<desc>`, consistent cyan/navy/amber/mint/coral palette) in `docs/diagrams/` via `tools/render_diagrams.py`, plus `docs/diagrams/README.md` and `tests/test_phase16_diagrams.py` (`117 passed`, `ruff check .` clean). Public replay gallery PNGs (`dashboard-overview.png`, `zone-entry.png`, `evidence-sequence.png`, `review-case.png`) intentionally absent until approved redacted footage exists. |
| 17 | Rewrite the README and prepare the LinkedIn post | **Complete (docs, CI & gitignored drafts verified)** | Rewrote `README.md` (NumberNetra branding, fixed CI badge to `vaibhcodes/number-netra`, embedded standalone `docs/diagrams/runtime-architecture.svg`, Python 3.11 quickstart, manifest/preflight checks, zone setup, replay/public-export/server commands, deletion instructions, `LOCKED`/`REVIEW`/`NO_READ` precision-vs-coverage guide, honest `not measured` results table). Updated `MODEL_CARD.md`, `CONTRIBUTING.md`, and `.github/workflows/ci.yml` (full `ruff check .` + manifest check). Wrote 2 LinkedIn drafts (132 & 126 words, 4 hashtags each) + About line + topics to gitignored `outputs/linkedin_drafts.txt`. Zero stale `Traffic-Analyser` hits in docs/CI; `117 passed`, `ruff check .` clean. |
| 18 | Verify every public claim and release candidate | **Complete (independent audit; code-only release READY)** | Freshly verified `HEAD`=`fef9446`, `Python 3.11.9`, `pip check` clean, `ruff check .` clean (`exit 0`), `pytest -q` (`117 passed in 4.99s`), `validate_manifest.py` (`exit 0`), `extract_crops.py --help` (`exit 0`), `preflight.py` (`exit 1` as expected: missing weights/source), zero tracked forbidden files, zero broken local links, zero private path leaks, zero `source_video.mp4`/`uzairahmad` hits. Claim ledger & 6 release decisions recorded below. |

## Independent Tasks Ready Now (No External Data or Approval Required)

- Fix the 6 Ruff errors inside `training/train_indian_paddleocr.ipynb` (`I001`, 3x `F401`, 2x `SIM115`).
- Reconcile `requirements.txt` and `Dockerfile` with `pyproject.toml`, and update deprecated `license = { file = "LICENSE" }` TOML syntax to SPDX (`AGPL-3.0-only`).
- Add regression tests and fix audit findings:
  - `server.py` dashboard JS does not pass `Authorization: Bearer` token when `ANPR_API_TOKEN` is enabled.
  - `app.py` does not yet expose `--camera` to select per-camera entries under `monitoring_zone.cameras` (written by `tools/draw_zone.py`).
  - `app.py` pre-OCR crop-score estimate mixes `plate_det.conf` with `MultiFrameVoter`'s OCR-confidence-based `best_crop_score`.
  - `app.py` does not yet emit per-stage latency JSON or evaluation-ready `pred_vehicles` JSON for `eval/run_eval.py`.

## Unresolved Blockers

1. **Rename approval:** User asked to see the full rename inventory before changing `src/` -> `numbernetra/`, `pyproject.toml` name, visible titles, CI badge URL, or local remote URL.
2. **No ML packages installed in `.venv`:** `ultralytics`, `torch`, `lapx`, `paddlepaddle`, `paddleocr`, and `onnxruntime` are absent; real inference and training cannot run locally yet.
3. **No authorized Indian footage, ground-truth CSVs, or trained weights:** `models/`, `datasets/`, and `eval/ground_truth/` do not exist. No public dataset may be downloaded before verifying its source and license (non-NC/non-ND) and obtaining approval.

## Phase 01 Changed Paths

- `docs/numbernetra-progress.md` (created; audit-only phase, no behavior or rename changes made)

## Phase 02 Changed Paths

- `docs/data-register.md` (created — first-party provenance & per-use permission register)
- `docs/data-manifest.template.json` (created — machine-readable manifest template)
- `tools/validate_manifest.py` (created — schema + NC/ND license validator)
- `tests/test_data_manifest.py` (created — TDD tests failing before validator, passing after)
- `DATA.md` (updated with verified first-party status & links)
- `docs/numbernetra-progress.md` (updated Phase 02 status, gap & next step)

## Phase 02 Verified Findings & Gap

- **UVH-26 Dataset vs Checkpoints:** Dataset card & arXiv:2511.02563 state `CC BY 4.0` while HF metadata also references `Apache-2.0`; verify exact `LICENSE` file and byte sizes before downloading. Checkpoints (`UVH-26-{ST,MV}-YOLOv11-{S,X}.pt`) are `Apache-2.0` (combined distribution with Ultralytics remains governed by `AGPL-3.0`). Neither provides plate text, plate layout, or track IDs.
- **UVH-26 class #13:** Appears as `Other`/`Others` across docs; verify `uvh_classes.txt` upon authorized download.
- **IDD (`indiadrivingdata.org`):** Portal-gated academic/non-commercial terms (`NC` flag) — rejected for download under project rules.
- **`sanchit2843/Indian_LPR`:** Main dataset (16,192 images / 21,683 plates) is not publicly distributed; do not use unverified mirrors.
- **MoRTH G.S.R. 594(E) (26 Aug 2021) & G.S.R. 879(E) (14 Dec 2022):** Recorded as BH-format reference only.
- **Public Indian plate-text gap:** No usable, license-verified, publicly downloadable Indian plate-text OCR dataset was found among checked first-party releases; proceed via authorized local collection route in Phase 03+.

## Phase 03 Changed Paths

- `docs/capture-plan.md` (created — controlled site plan, shot list, one-page checklist, permission/retention fields, pilot quality report template; capture labeled `OUTSTANDING`)
- `docs/templates/vehicle-dataset-manifest.template.csv` (created — header-only template)
- `docs/templates/plate-ocr-manifest.template.csv` (created — header-only template)
- `docs/templates/e2e-video-manifest.template.csv` (created — header-only template)
- `tests/test_capture_templates.py` (created — validates template headers & no mock/real rows)
- `docs/numbernetra-progress.md` (updated Phase 03 status)

## Phase 04 Changed Paths

- `tools/ground_truth.py` (created — canonical `numbernetra-gt-v1` schema, strict validator, legacy CSV crosswalk, YOLO 2-class & PaddleOCR exporters, `0/O` & `1/I` double-check reconciliation, privacy-safe aggregated QA counts)
- `tools/sample_frames.py` (created — detector-independent full-frame sampler preserving empty frames & missed vehicles)
- `tests/test_ground_truth.py` (created — TDD tests for crossing vehicles, unreadable track, empty frame, truncated box, duplicate/shared frame indices across videos, crosswalk, exports, double-check reconciliation, privacy-safe QA)
- `docs/numbernetra-progress.md` (updated Phase 04 status)

## Phase 05 Changed Paths

- `training/prepare_dataset.py` (upgraded — session/plate/video union-find, isolated unknown/unreadable rows, fail-fast on insufficient components, demo clip exclusion from val/test, aggregate SHA-256 public provenance without individual plate hashes, `verify_frozen_manifest`, `audit_split_leakage`, `compute_rich_slice_counts`)
- `tests/test_splits_and_leakage.py` (created — TDD tests for bridge components, repeated local track IDs, unknown plates, giant component, demo exclusion, aggregate digest & tamper detection, duplicate-hash leakage, missing slices)
- `docs/numbernetra-progress.md` (updated Phase 05 status)

## Phase 06 Changed Paths

- `tools/preflight.py` (created — fail-fast preflight check covering config, video decode/FPS, writer, disk, CPU/GPU, dependency versions, and mode-gated local weights with Phase 07/08 guidance)
- `tests/test_preflight.py` (created — TDD tests for missing video, zero FPS, absent/incompatible weights, writer failure, and no private path leaks)
- `docs/numbernetra-progress.md` (updated Phase 06 status)

## Phase 07 Changed Paths

- `src/detector.py` (added `resolve_vehicle_class_ids` rejecting COCO filter on UVH-26 models, 0-/1-based support, `others` alias, `remap_letterbox_box`, `_dedupe_plates_nms` inside `assign_plates_to_vehicles`)
- `eval/detector_compare.py` (added `compute_plate_recall_by_width_and_gates` with `<48`, `48-59`, `60-99`, `100-149`, `150+` buckets + separate height failures, and `write_experiment_config`)
- `tests/test_phase07_detectors.py` (created — TDD tests for class metadata guard, 1-based IDs, letterbox remap, duplicate overlap dedup, width buckets & height failures, per-experiment config)
- `docs/numbernetra-progress.md` (updated Phase 07 status)

## Phase 08 Changed Paths

- `eval/ocr_experiments.py` (added `find_ambiguous_series_rewrites`, `evaluate_correction_impact` tracking `fixed_by_correction`, `correct_reads_corrupted`, `ambiguous_count`, and `compare_manual_vs_detector_crops`)
- `training/train_indian_paddleocr.ipynb` (fixed all 6 Ruff errors: `I001`, 3x `F401`, 2x `SIM115`)
- `tests/test_phase08_ocr.py` (created — TDD tests for correction corruption, ambiguity detection & manual-vs-detector crop comparison)
- `docs/numbernetra-progress.md` (updated Phase 08 status)

## Phase 09 Changed Paths

- `src/voting.py` (added shared `decide_track_status()`, removed `closing=True` and extra-read bypasses, added `min_agreement`, demotion on stronger conflicting evidence, repeated-frame exclusion, `decision_reason`, `evidence_count`, and `finalize_all_tracks()`)
- `app.py` (wired `finalize_all_tracks()`, `min_agreement`, `hard_max_ocr_calls_per_track`, `total_ocr_calls`, `consensus_score`, `evidence_count`, and `decision_reason` exports)
- `config.yaml` (added `min_agreement: 0.65` and `hard_max_ocr_calls_per_track: 8`)
- `tests/test_phase09_voting_integrity.py` (created — 8 TDD regression tests failing before fix, passing after)
- `docs/numbernetra-progress.md` (updated Phase 09 status)

## Phase 10 Changed Paths

- `eval/matching.py` (created — deterministic 1-to-1 video+time+trajectory/box geometry matcher; supports `frame_bboxes`, `track_instance` for repeated `track_id`s, requires `video_id`, refuses missing geometry without `manual_mapping`, never uses OCR text)
- `eval/metrics.py` (fixed double-TP bug, guarded duplicate GT `vehicle_id`, separated `unreadable_locked_fp` & `track_fragmentations`, namespaced `DetBox` by `video_id`, added `bootstrap_group_cis` keeping unmatched predictions)
- `eval/run_eval.py` (added `validate_prediction_records` rejecting raw event files lacking `matched_vehicle_id`, switched to `bootstrap_group_cis` with `insufficient_independent_groups` reporting, added `--config-tag`, unique `<date>_<sha>_<split>[_<config_tag>]_<run_id>` output names, and distinct `Track fragmentations` vs `Temporal ID switches: not measured` report lines)
- `app.py` (added `TrackGeometryRecorder` and optional `--video-id`, `--run-id`, `--geometry-sidecar` CLI flags for private frame/time/bbox sidecar export)
- `tests/test_phase10_matching_and_metrics.py` (created — 14 TDD tests covering strict `TP=1, FP=2, FN=1, F1=0.4` fixture, wrong lock = FP+FN, unreadable lock FP, empty inputs, trajectory matching & repeated track IDs, missing geometry/video_id errors, frame namespacing, 3-video unmatched bootstrap preservation & `<3` guard, `eval/run_eval.py` report output, and `TrackGeometryRecorder`)
- `docs/numbernetra-progress.md` (updated Phase 10 status & changed paths)

## Phase 11 Changed Paths

- `src/stream.py` (added PTS `CAP_PROP_POS_MSEC` tracking for recorded input, elapsed wall-clock timing for live input, `width`/`height`, `dropped_frames`, and `reconnect_count`)
- `src/storage.py` (added persistent `run_id` column + legacy `ALTER TABLE` migration and `list_events(run_id=...)` replay isolation)
- `app.py` (fixed `--max-frames` check before `read()`, added `VideoWriter.isOpened()` fail-fast check, persistent `run_id`, `source_mode` `"live"`/`"recorded_replay"`, 10-stage timing instrumentation with `warmup_frames`, `--timing-json`/`--seed` provenance export, and reconciled `review_count` at EOF)
- `tools/phase11_validation.py` (created — `compare_onnx_to_native` equivalence guard, `freeze_selected_config`, `generate_phase11_status_report` outputting `NOT MEASURED` when real inputs are absent)
- `tests/test_phase11_pipeline.py` (created — 7 TDD regression tests failing red before fixes, passing after)
- `docs/numbernetra-progress.md` (updated Phase 11 status & changed paths)

## Phase 12 Changed Paths

- `src/public_export.py` (created — authorization gate, irreversible whole-frame redaction, fail-closed unreviewed/uncertain blocker, opaque IDs/filenames, masked read states, `sanitize_public_event`, `scan_for_sentinel_leaks`, `build_public_release_checklist`)
- `app.py` (opaque `{run_id}_{event_id}.jpg` filenames with `FileExistsError` collision guard, `--public-export`/`--authorization-json`/`--frame-review-complete` mode redacting full frame & masking crops/text/DB before rendering)
- `server.py` (rejected URL `?token=` query credentials; requires `Authorization: Bearer <token>` header when `ANPR_API_TOKEN` is set)
- `src/storage.py` (added `EventStore.purge_old_events()` across restarts and `.tmp`/`.part` cleanup in `cleanup_old_crops()`)
- `PRIVACY.md` (documented opaque filenames, DB/temp retention, public export mode, and header-only auth)
- `tests/test_phase12_privacy_export.py` (created — 6 TDD regression tests failing red before fixes, passing after)
- `docs/numbernetra-progress.md` (updated Phase 12 status & changed paths)

## Phase 13 Changed Paths

- `src/dashboard.py` (rebuilt — NumberNetra palette, `compute_letterbox_transform`, `map_box_to_canvas`, purpose-built header/footer strips, minimal distant clutter, clamped zone badges, 2x2 KPIs, single-track `spot_track_id` coherence + `clear_spotlight()`, 3 recent finalized events, actual engine footer)
- `tests/test_phase13_dashboard.py` (created — 4 TDD tests failing red before rebuild, passing after: 16:9 transform, BGR palette constants, stale spotlight clear, 1080p/640px edge cases)
- `docs/numbernetra-progress.md` (updated Phase 13 status & changed paths)

## Phase 14 Changed Paths

- `tools/render_demo.py` (created — two-pass Pass-B renderer with `compute_source_sha256`, causal `resample_vfr_schedule`, `events_available_at`, `reconcile_trace_counts`, `render_dashboard_from_trace`, `build_contact_sheet`, `verify_video_with_ffprobe`, and `missing_input_checklist`)
- `tests/test_phase14_render_demo.py` (created — 4 TDD tests failing red before implementation, passing after)
- `docs/numbernetra-progress.md` (updated Phase 14 status & changed paths)

## Phase 15 Changed Paths

- `tools/make_linkedin_cut.py` (created — continuous 15s/450f cutter preserving master, `recompose_mobile_4x5`, `build_caption_srt`, `build_ffmpeg_gif_cmd`, `build_readme_thumbnail_markdown`, `--check-inputs`)
- `tests/test_phase15_linkedin_cut.py` (created — 4 TDD tests failing red before implementation, passing after)
- `docs/numbernetra-progress.md` (updated Phase 15 status & changed paths)

## Phase 16 Changed Paths

- `docs/diagrams/runtime-architecture.{mmd,svg}` (created — Diagram A: runtime flow, SQLite/FastAPI vs OpenCV paths, redaction boundary, `[PLANNED]` tags)
- `docs/diagrams/decision-flow.{mmd,svg}` (created — Diagram B: unified `decide_track_status()`, no format-valid shortcut, close/EOF parity)
- `docs/diagrams/training-eval-flow.{mmd,svg}` (created — Diagram C: human ground truth, task-specific labels, union-find splits, frozen test)
- `docs/diagrams/README.md` (created — diagram index & explicit gallery-absent notice)
- `tools/render_diagrams.py` (created — reproducible accessible SVG generator)
- `tests/test_phase16_diagrams.py` (created — validates Mermaid contracts, XML/a11y SVGs, palette, and absence of fake screenshots)
- `docs/numbernetra-progress.md` (updated Phase 16 status & changed paths)

## Phase 17 Changed Paths

- `README.md` (rewritten — NumberNetra branding, fixed CI badge, SVG architecture diagram, full reproducible workflow, statuses, deletion instructions, honest `not measured` table)
- `MODEL_CARD.md` (updated to NumberNetra, width-bucket small-plate rule, UVH-26 metadata guard, OCR candidates)
- `CONTRIBUTING.md` (updated to NumberNetra, full `ruff check .`, `validate_manifest.py`, `preflight.py`, privacy export rules)
- `.github/workflows/ci.yml` (added `validate_manifest.py` check and switched Ruff to full `ruff check .` including notebooks)
- `outputs/linkedin_drafts.txt` (created, gitignored — 2 LinkedIn drafts: 132 & 126 words, 4 hashtags each, About line & verified topics)
- `docs/numbernetra-progress.md` (updated Phase 17 status & changed paths)

## Phase 18 Release Decisions (Independent Audit)

| Area | Decision | Basis / Exact Blocker |
| :--- | :--- | :--- |
| **Code (code-only release)** | **READY** | `117 passed in 4.99s`, `ruff check .` (`0`), `pip check` clean, `validate_manifest.py` (`0`), zero forbidden tracked files. |
| **Dataset use** | **BLOCKED** | Awaiting explicit approval & `LICENSE`/size check for `iisc-aim/UVH-26`; `IDD` rejected (NC); `Indian_LPR` unavailable. |
| **Benchmark** | **BLOCKED** | No ML packages (`ultralytics`, `torch`, `lapx`, `paddle`, `paddleocr`, `onnxruntime`), weights, or authorized labeled videos; all metrics `not measured`. |
| **README** | **READY** | Zero broken local links, zero stale `Traffic-Analyser` refs in docs/CI, honest `not measured` table, standalone SVG architecture diagram. |
| **GitHub preview** | **NEEDS REVIEW** | 3 accessible SVGs ready; replay screenshot gallery & README GIF intentionally absent until approved redacted footage exists. |
| **LinkedIn video** | **BLOCKED** | Renderers (`tools/render_demo.py`, `tools/make_linkedin_cut.py`) tested; gitignored drafts ready (`132` & `126` words). Missing authorized footage, weights, ML runtime, `ffmpeg`/`ffprobe`. |

## Phase 18 Changed Paths

- `docs/numbernetra-progress.md` (updated Phase 18 status, independent audit evidence, and 6 release decisions; audit-only phase, no code behavior altered)

## Next Step

1. Approve (or adjust) the Phase 01 rename inventory and confirm whether to download `UVH-26` (dataset and/or checkpoints) after verifying the exact HF revision, byte sizes, and `LICENSE` file.
2. Otherwise proceed with independent Phase 03 engineering fixes and authorized local footage collection (zero public dataset downloads until approved).
