# Privacy Notice

Vehicle registration plates are **personal data** because they can be linked to identifiable individuals and vehicle owners.

## Purpose Limitation
This software is intended solely for authorized traffic analytics, parking/access management, and computer vision research on footage the operator has explicit legal permission to process.

## Data Minimization & Demos
- Never commit raw CCTV videos, plate crops, datasets, or logs containing real plates to version control.
- Any demo GIF, video, or screenshot published publicly must come from footage you recorded or have permission to use, with **other people's plates blurred**.
- Only process footage you own or have explicit legal permission to use.

## Retention
- Plate crops written to `outputs/crops/` use opaque `{run_id}_{event_id}.jpg` filenames (never embedding plate text) and are protected against overwrite collisions.
- `src.storage.cleanup_old_crops()` deletes expired image and temporary files (`.jpg`, `.jpeg`, `.png`, `.tmp`, `.part`) older than `dashboard.crop_retention_days` (default: **7 days**) on startup of both `app.py` and `server.py`.
- `EventStore.purge_old_events()` removes expired SQLite records across restarts so old rows do not persist indefinitely.
- Operators should configure a retention policy for `outputs/events.db`, `outputs/detections.csv`, and `outputs/detections.json` aligned with local law (including India's DPDP Act, 2023 where applicable).

## Public Export Mode
- `app.py --public-export` fails fast unless `--authorization-json` proves both `analysis_authorized: true` and `public_distribution_authorized: true` with `is_reference_recording: false`.
- Persistent raw crops and raw full plate text are disabled by default in public export mode; outputs use opaque `run_id`, `event_id`, and `track_alias` values plus masked read states (`LOCKED_MASKED`, `REVIEW_MASKED`, `NO_READ_MASKED`) — never invented digits.
- Non-cleared plates, faces, and manual mask regions across the **entire frame** (including distant traffic and out-of-zone vehicles) are irreversibly masked before scaling or composing crops, sidebars, history, or overlays.
- Unreviewed or uncertain frames fail closed as publication blockers (`--frame-review-complete` required).
- Run `src.public_export.scan_for_sentinel_leaks()` and `build_public_release_checklist()` before releasing any public asset.

## Access Control
- `server.py` binds to `127.0.0.1` (localhost only) by default.
- Binding to any non-localhost address fails fast unless `ANPR_API_TOKEN` is set; all `/api/*` endpoints then require `Authorization: Bearer <token>` header credentials. URL query tokens (`?token=`) are rejected so credentials never leak into URLs, logs, proxies, or screen recordings.
- All dynamic text in the web dashboard is HTML-escaped to prevent XSS.
