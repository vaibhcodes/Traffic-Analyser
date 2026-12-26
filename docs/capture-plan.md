# NumberNetra Real Footage Capture & Labeling Plan

> **Capture status: `OUTSTANDING` (no authorized Indian footage is present locally yet).**
> Do **not** use the submitted screen recording or any excluded third-party footage for training, evaluation, or public demos. Do **not** assume site access or manufacture footage.

## 1. Controlled Site & Safety Design

- **Site:** Authorized Indian parking entrance or campus gate with a **fixed, elevated camera** viewing approaching traffic.
- **Safety:** Mount/operate the camera from a safe, off-lane location with **zero intervention in moving traffic** and **no staged hazards**.
- **Participants & Permissions:** Collect **separate, written** permissions:
  1. `processing_consent` — permission to store frames/crops privately for model development and evaluation.
  2. `public_display_consent` — separate permission to show frames/video publicly on GitHub or LinkedIn (blur all non-consenting/third-party plates & faces regardless).
- **Separate Demo Clip:** Reserve a **dedicated authorized clip** specifically cleared for GitHub and LinkedIn (`demo_authorized=true`, `public_display_consent=true`), strictly separate from validation and frozen test clips.
- **Opaque Identifiers:** Assign opaque IDs (`video_id`, e.g., `vid_0001`; `camera_id`, e.g., `cam_001`). Store the real-world camera/location mapping in a **private, gitignored file only** — never commit it.

## 2. Three Required Inputs & Local-Only Manifest Templates

| Input Purpose | Required Labels | Local-Only Template (never commit filled files) |
| :--- | :--- | :--- |
| **1. Vehicle dataset** | Full frames + vehicle bounding boxes + Indian class (`UVH-26` taxonomy) | `docs/templates/vehicle-dataset-manifest.template.csv` |
| **2. Plate detector & OCR** | Plate boxes + layout (`plate_one_line` / `plate_two_line`) + human-confirmed text (`unreadable` allowed) | `docs/templates/plate-ocr-manifest.template.csv` |
| **3. End-to-end evaluation** | Continuous videos + timed, stable `vehicle_id` (`first_frame`..`last_frame`) + attributes | `docs/templates/e2e-video-manifest.template.csv` |

*(Never commit filled CSVs, videos, crops, or plate text. Track frozen test membership by SHA-256 hashes only via `training/prepare_dataset.py`.)*

## 3. Capture Strategy & Split Independence

- **Calibration sample first:** Record a **short calibration clip (10–15 s)** and fill out the Pilot Quality Report below **before** collecting longer sessions.
- **Master clip target:** Prefer a clean **60–90 second uninterrupted master** (allows selecting a clean **49.53 s** segment with natural entry/exit buffers).
- **Independent sessions per split:** Collect **separate sessions with different vehicles** for `train`, `val`, and `test`:
  - Never split frames from the same video or vehicle across `train`/`val`/`test`.
  - Log **repasses of identical plates** explicitly (`repass_flag=true` / `repass_of_plate_hash`) and **keep them out of independent test evidence** (count only unique vehicles in test generalization claims).
- **Why 1080p alone is insufficient:** A 1080p full frame can still produce tiny (<40 px wide), motion-blurred, or glare-washed plates. Inspect **original-resolution crops** before scaling collection.

## 4. Shot List (Safe, Controlled Capture)

- [ ] Approaching passenger cars (white private, yellow commercial, green EV if present, black rental if present)
- [ ] Two-wheelers (scooters/motorcycles, including stacked two-line plates)
- [ ] Three-wheelers / auto-rickshaws (where permitted on site)
- [ ] Partially overlapping / queuing vehicles (safe slow gate entry)
- [ ] Both single-line (`plate_one_line`) and stacked two-line (`plate_two_line`) plates
- [ ] Range of distances inside and approaching the monitoring zone (`<60 px`, `60–99 px`, `100–149 px`, `>=150 px`)
- [ ] Empty frames (no vehicles in zone — tests false positives)
- [ ] Hard negatives (text on signage, bumpers, uniforms, advertising decals)
- [ ] Naturally unreadable plates (far distance, heavy shadow, glare, angle) labeled `readable=no` / `unreadable`
- [ ] Day session and night/dusk session (separately tagged `day_or_night`)

## 5. One-Page Collection Checklist

- [ ] Site owner written authorization obtained (`processing_consent`)
- [ ] Separate `public_display_consent` obtained for any demo-designated clip
- [ ] Camera mounted securely on fixed elevated support away from active lane
- [ ] Opaque `camera_id` and `video_id` assigned; real mapping stored offline/gitignored
- [ ] Fixed exposure/shutter set (avoid long auto-exposure blur at dusk/night)
- [ ] 10–15 s calibration sample recorded and inspected at 100% crop zoom
- [ ] Pilot Quality Report completed (pass/adjust before full recording)
- [ ] 60–90 s uninterrupted masters recorded across separate `train`/`val`/`test` sessions
- [ ] Dedicated demo clip recorded & queued for blurring of non-consenting plates/faces
- [ ] Retention dates assigned (`raw_video_delete_on`, `crops_delete_on`) in private register
- [ ] Raw media stored in encrypted/private local folder outside Git

## 6. Permission & Retention Fields

| Field | Required Values / Format | Purpose |
| :--- | :--- | :--- |
| `video_id` / `camera_id` | Opaque IDs (`vid_XXXX`, `cam_XXX`) | Prevent leaking site/owner details |
| `processing_consent` | `yes` / `no` (+ offline doc ref) | Legal basis for local processing/training/eval |
| `public_display_consent` | `yes` / `no` (+ offline doc ref) | Separate clearance for GitHub / LinkedIn display |
| `demo_authorized` | `true` / `false` | Marks the single clip cleared for public demo |
| `retention_until` | `YYYY-MM-DD` | Hard deletion date for raw footage / crops |
| `repass_flag` | `true` / `false` | Excludes repeat vehicles from independent test claims |

*(Default crop retention in `config.yaml`: `dashboard.crop_retention_days: 7`.)*

## 7. Pilot Quality Report Template

| Check | Target / Guidance | Observed Value | Pass / Adjust |
| :--- | :--- | :--- | :--- |
| Calibration `video_id` / `camera_id` | Opaque IDs | `not captured` | `OUTSTANDING` |
| Resolution & FPS | e.g. 1920x1080 @ 25–30 FPS | `not measured` | `OUTSTANDING` |
| Codec / bitrate / chroma | Low-compression H.264/H.265 | `not measured` | `OUTSTANDING` |
| Original-res plate width (zone entry) | Check `<60`, `60–99`, `100–149`, `>=150` px | `not measured` | `OUTSTANDING` |
| Focus / depth of field | Sharp strokes across zone band | `not measured` | `OUTSTANDING` |
| Shutter / motion blur | Minimize smear at gate speed | `not measured` | `OUTSTANDING` |
| Glare / headlight bloom | Characters legible without clipping | `not measured` | `OUTSTANDING` |
| Viewing angle (pitch / yaw) | Minimal keystone / skew | `not measured` | `OUTSTANDING` |
| Rolling shutter skew | Straight vertical plate edges | `not measured` | `OUTSTANDING` |
| Night exposure / noise | Check readability under gate lighting | `not measured` | `OUTSTANDING` |
| Recommendation | Proceed / reposition / adjust shutter | `awaiting calibration clip` | `OUTSTANDING` |
