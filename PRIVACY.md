# Privacy Notice

Vehicle registration plates are **personal data** because they can be linked to identifiable individuals and vehicle owners.

## Purpose Limitation
This software is intended solely for authorized traffic analytics, parking/access management, and computer vision research on footage the operator has explicit legal permission to process.

## Data Minimization & Demos
- Never commit raw CCTV videos, plate crops, datasets, or logs containing real plates to version control.
- Any demo GIF, video, or screenshot published publicly must come from footage you recorded or have permission to use, with **other people's plates blurred**.
- Only process footage you own or have explicit legal permission to use.

## Retention
- Plate crops written to `outputs/crops/` are automatically deleted after `dashboard.crop_retention_days` (default: **7 days**) by `src.storage.cleanup_old_crops()` on startup of both `app.py` and `server.py`.
- Operators should configure a retention policy for `outputs/events.db`, `outputs/detections.csv`, and `outputs/detections.json` aligned with local law (including India's DPDP Act, 2023 where applicable).

## Access Control
- `server.py` binds to `127.0.0.1` (localhost only) by default.
- Binding to any non-localhost address fails fast unless `ANPR_API_TOKEN` is set; all `/api/*` endpoints then require `Authorization: Bearer <token>` (or `?token=`).
- All dynamic text in the web dashboard is HTML-escaped to prevent XSS.
