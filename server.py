"""Hardened FastAPI Web Dashboard reading live events directly from SQLite.

Security:
  - Binds to 127.0.0.1 by default.
  - If bound to any non-localhost host, requires ANPR_API_TOKEN env var (fails fast if missing).
  - Escapes all dynamic text in HTML to prevent XSS from noisy OCR output.
  - Cleans up old plate crops on startup based on `dashboard.crop_retention_days`.
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from src.storage import EventStore, cleanup_old_crops

DB_PATH = Path(os.environ.get("ANPR_DB_PATH", "outputs/events.db"))
CSV_LOG = Path(os.environ.get("ANPR_CSV_PATH", "outputs/detections.csv"))
JSON_LOG = Path(os.environ.get("ANPR_JSON_PATH", "outputs/detections.json"))
CROPS_DIR = Path(os.environ.get("ANPR_CROPS_DIR", "outputs/crops"))
CROP_RETENTION_DAYS = float(os.environ.get("ANPR_CROP_RETENTION_DAYS", "7"))
BIND_HOST = os.environ.get("ANPR_HOST", "127.0.0.1")
BIND_PORT = int(os.environ.get("ANPR_PORT", "8000"))

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_exposed_host(host: str) -> bool:
    return host.strip().lower() not in LOCAL_HOSTS


def check_token_policy(host: str, token: str | None) -> None:
    """Fail fast if binding beyond localhost without an explicit API token."""
    if is_exposed_host(host) and not (token and token.strip()):
        raise RuntimeError(
            f"Refusing to expose server on '{host}' without ANPR_API_TOKEN set. "
            "Set ANPR_API_TOKEN or bind to 127.0.0.1."
        )


def verify_api_token(
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> None:
    expected = os.environ.get("ANPR_API_TOKEN", "").strip()
    if not expected:
        return
    if token is not None:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: URL query tokens are rejected; use Authorization: Bearer header.",
        )
    provided = ""
    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not (provided and hmac.compare_digest(provided, expected)):
        raise HTTPException(status_code=401, detail="Unauthorized: valid ANPR_API_TOKEN required.")


app = FastAPI(title="Indian ANPR Control Center", version="1.0.0")

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Indian ANPR Control Center</title>
  <style>
    :root {
      --bg: #0c1014; --card: #141a20; --border: #28323c;
      --cyan: #28d2e6; --green: #50dc78; --yellow: #f5d228; --red: #f04b4b; --blue: #32a5f5;
      --text: #f2f4f8; --muted: #9ba0aa;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 24px; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
    .brand { display: flex; gap: 12px; align-items: center; }
    .badge-in { background: var(--blue); color: #fff; font-weight: 800; padding: 10px 14px; border-radius: 10px; font-size: 18px; }
    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    .kpi-label { color: var(--muted); font-size: 12px; letter-spacing: 0.08em; margin-bottom: 8px; }
    .kpi-val { font-size: 32px; font-weight: 700; }
    .kpi-green { border-left: 4px solid var(--green); }
    .kpi-yellow { border-left: 4px solid var(--yellow); }
    .kpi-red { border-left: 4px solid var(--red); }
    .kpi-blue { border-left: 4px solid var(--blue); }
    .plate-chip {
      display: inline-flex; align-items: center; border-radius: 6px; overflow: hidden;
      border: 2px solid #888; font-weight: 800; letter-spacing: 0.08em; font-size: 15px;
    }
    .plate-ind { background: #0f4bb4; color: #fff; padding: 4px 7px; font-size: 10px; }
    .plate-num { padding: 4px 10px; color: #111; background: #f2f4f6; }
    .plate-num.COMMERCIAL { background: #f5cd23; color: #111; }
    .plate-num.EV { background: #2da54b; color: #fff; }
    .plate-num.RENTAL { background: #1e1e1e; color: #f5d228; }
    .plate-num.TEMP { background: #f5cd23; color: #c81919; }
    .plate-num.TRADE_CERT { background: #d2322d; color: #fff; }
    .unvalidated { color: var(--yellow); font-weight: 700; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); font-size: 14px; }
    th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }
    .pill-ok { background: #1e3b24; color: var(--green); padding: 3px 10px; border-radius: 99px; font-weight: 700; font-size: 12px; }
    .pill-review { background: #3b351e; color: var(--yellow); padding: 3px 10px; border-radius: 99px; font-weight: 700; font-size: 12px; }
    .pill-fail { background: #3b1e24; color: var(--red); padding: 3px 10px; border-radius: 99px; font-weight: 700; font-size: 12px; }
    a.btn { color: var(--cyan); text-decoration: none; font-size: 13px; margin-left: 14px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="badge-in">IN</div>
      <div>
        <h2 style="font-size:20px;">ANPR Control Center</h2>
        <div style="color:var(--muted);font-size:13px;">Indian Number Plate Recognition &bull; SQLite Live Events</div>
      </div>
    </div>
    <div>
      <a class="btn" href="/api/export/csv">Download CSV</a>
      <a class="btn" href="/api/export/json">Download JSON</a>
    </div>
  </header>

  <section class="kpis">
    <div class="card kpi-green"><div class="kpi-label">LOCKED (VALID)</div><div class="kpi-val" id="kRead">0</div></div>
    <div class="card kpi-yellow"><div class="kpi-label">REVIEW</div><div class="kpi-val" id="kReview">0</div></div>
    <div class="card kpi-red"><div class="kpi-label">NO READ</div><div class="kpi-val" id="kFail">0</div></div>
    <div class="card kpi-blue"><div class="kpi-label">TOTAL EVENTS</div><div class="kpi-val" id="kTotal">0</div></div>
  </section>

  <section class="card">
    <h3 style="font-size:14px;color:var(--muted);letter-spacing:0.08em;">DETECTION HISTORY</h3>
    <table>
      <thead>
        <tr><th>Track</th><th>Plate</th><th>Type</th><th>Category</th><th>Format</th><th>Confidence</th><th>Reads</th><th>Time</th><th>Status</th></tr>
      </thead>
      <tbody id="rows"><tr><td colspan="9" style="color:var(--muted);">No detections yet.</td></tr></tbody>
    </table>
  </section>

  <script>
    function esc(v) {
      return String(v ?? '').replace(/[&<>"']/g, ch => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
      }[ch]));
    }
    const SAFE_CATS = new Set(['PRIVATE','COMMERCIAL','EV','RENTAL','TEMP','TRADE_CERT']);
    async function refresh() {
      const res = await fetch('/api/detections');
      if (!res.ok) return;
      const data = await res.json();
      const events = data.events || [];
      const locked = events.filter(e => e.status === 'LOCKED' && e.is_valid_indian).length;
      const review = events.filter(e => e.status === 'REVIEW').length;
      const fail = events.filter(e => e.status === 'NO_READ').length;
      document.getElementById('kRead').textContent = String(locked);
      document.getElementById('kReview').textContent = String(review);
      document.getElementById('kFail').textContent = String(fail);
      document.getElementById('kTotal').textContent = String(events.length);
      const tbody = document.getElementById('rows');
      if (!events.length) return;
      tbody.innerHTML = events.slice().reverse().map(e => {
        const cat = SAFE_CATS.has(e.plate_category) ? e.plate_category : 'PRIVATE';
        const isValidated = e.status === 'LOCKED' && Boolean(e.is_valid_indian);
        const plateHtml = isValidated
          ? `<span class="plate-chip"><span class="plate-ind">IND</span><span class="plate-num ${cat}">${esc(e.plate_formatted)}</span></span>`
          : (e.status === 'REVIEW'
            ? `<span class="unvalidated">${esc(e.plate_text)} (REVIEW)</span>`
            : `<span style="color:var(--red);font-weight:700;">NO READ</span>`);
        const pillCls = isValidated ? 'pill-ok' : (e.status === 'REVIEW' ? 'pill-review' : 'pill-fail');
        return `
          <tr>
            <td>#${esc(e.track_id)}</td>
            <td>${plateHtml}</td>
            <td>${esc(e.vehicle_type)}</td>
            <td>${esc(e.plate_category)}</td>
            <td>${esc(e.format_type)}</td>
            <td>${Math.round((Number(e.confidence) || 0) * 100)}%</td>
            <td>${esc(e.reads)}</td>
            <td>${esc(e.timestamp_sec)}s</td>
            <td><span class="${pillCls}">${esc(e.status)}</span></td>
          </tr>`;
      }).join('');
    }
    refresh();
    setInterval(refresh, 2000);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.get("/api/detections", dependencies=[Depends(verify_api_token)])
def get_detections() -> JSONResponse:
    if DB_PATH.exists():
        store = EventStore(DB_PATH)
        return JSONResponse({"events": store.list_events(limit=500), "source": "sqlite"})
    return JSONResponse({"events": [], "source": "sqlite"})


@app.get("/api/export/csv", dependencies=[Depends(verify_api_token)])
def export_csv():
    if not CSV_LOG.exists():
        return JSONResponse({"error": "No CSV log generated yet."}, status_code=404)
    return FileResponse(CSV_LOG, filename="indian_anpr_detections.csv", media_type="text/csv")


@app.get("/api/export/json", dependencies=[Depends(verify_api_token)])
def export_json():
    if not JSON_LOG.exists():
        return JSONResponse({"error": "No JSON log generated yet."}, status_code=404)
    return FileResponse(JSON_LOG, filename="indian_anpr_detections.json", media_type="application/json")


if __name__ == "__main__":
    import uvicorn

    check_token_policy(BIND_HOST, os.environ.get("ANPR_API_TOKEN"))
    cleanup_old_crops(CROPS_DIR, CROP_RETENTION_DAYS)
    uvicorn.run("server:app", host=BIND_HOST, port=BIND_PORT, reload=False)
