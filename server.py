"""FastAPI Web Dashboard Server for Indian ANPR Control Center.

Run:
  python server.py
Then open http://localhost:8000 in your browser.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

app = FastAPI(title="Indian ANPR Control Center", version="1.0.0")

OUTPUTS_DIR = Path("outputs")
JSON_LOG = OUTPUTS_DIR / "detections.json"
CSV_LOG = OUTPUTS_DIR / "detections.csv"

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Indian ANPR Control Center</title>
  <style>
    :root {
      --bg: #0c1014; --card: #141a20; --border: #28323c;
      --cyan: #28d2e6; --green: #50dc78; --red: #f04b4b; --blue: #32a5f5;
      --text: #f2f4f8; --muted: #9ba0aa;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 24px; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }
    .brand { display: flex; gap: 12px; align-items: center; }
    .badge-in { background: var(--blue); color: #fff; font-weight: 800; padding: 10px 14px; border-radius: 10px; font-size: 18px; }
    .live { border: 1px solid #5c2a2a; color: #ff8080; background: #2d1818; padding: 6px 12px; border-radius: 99px; font-size: 12px; font-weight: 700; }
    .kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 20px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    .kpi-label { color: var(--muted); font-size: 12px; letter-spacing: 0.08em; margin-bottom: 8px; }
    .kpi-val { font-size: 32px; font-weight: 700; }
    .kpi-green { border-left: 4px solid var(--green); }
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
    .plate-num.TEMP { background: #d2322d; color: #fff; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); font-size: 14px; }
    th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }
    .pill-ok { background: #1e3b24; color: var(--green); padding: 3px 10px; border-radius: 99px; font-weight: 700; font-size: 12px; }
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
        <div style="color:var(--muted);font-size:13px;">Indian Number Plate Recognition &bull; BoT-SORT &bull; Multi-Frame Voting</div>
      </div>
    </div>
    <div>
      <span class="live">&#9679; LIVE LOG</span>
      <a class="btn" href="/api/export/csv">Download CSV</a>
      <a class="btn" href="/api/export/json">Download JSON</a>
    </div>
  </header>

  <section class="kpis">
    <div class="card kpi-green"><div class="kpi-label">PLATES READ</div><div class="kpi-val" id="kRead">0</div></div>
    <div class="card kpi-red"><div class="kpi-label">NO READ</div><div class="kpi-val" id="kFail">0</div></div>
    <div class="card kpi-blue"><div class="kpi-label">TOTAL EVENTS</div><div class="kpi-val" id="kTotal">0</div></div>
  </section>

  <section class="card">
    <h3 style="font-size:14px;color:var(--muted);letter-spacing:0.08em;">DETECTION HISTORY</h3>
    <table>
      <thead>
        <tr><th>Track</th><th>Plate</th><th>Type</th><th>Category</th><th>Format</th><th>Confidence</th><th>Reads</th><th>Time</th><th>Status</th></tr>
      </thead>
      <tbody id="rows"><tr><td colspan="9" style="color:var(--muted);">No detections yet. Run <code>python app.py --source ...</code> to populate logs.</td></tr></tbody>
    </table>
  </section>

  <script>
    async function refresh() {
      const res = await fetch('/api/detections');
      const data = await res.json();
      const events = data.events || [];
      const read = events.filter(e => e.status === 'LOCKED' && e.plate_text !== 'NO_READ').length;
      const fail = events.length - read;
      document.getElementById('kRead').textContent = read;
      document.getElementById('kFail').textContent = fail;
      document.getElementById('kTotal').textContent = events.length;
      const tbody = document.getElementById('rows');
      if (!events.length) return;
      tbody.innerHTML = events.slice().reverse().map(e => `
        <tr>
          <td>#${e.track_id}</td>
          <td>${e.status === 'LOCKED'
            ? `<span class="plate-chip"><span class="plate-ind">IND</span><span class="plate-num ${e.plate_category}">${e.plate_formatted}</span></span>`
            : `<span style="color:var(--red);font-weight:700;">NO READ</span>`}</td>
          <td>${e.vehicle_type}</td>
          <td>${e.plate_category}</td>
          <td>${e.format_type}</td>
          <td>${Math.round((e.confidence || 0) * 100)}%</td>
          <td>${e.reads}</td>
          <td>${e.timestamp_sec}s</td>
          <td><span class="${e.status === 'LOCKED' ? 'pill-ok' : 'pill-fail'}">${e.status}</span></td>
        </tr>`).join('');
    }
    refresh();
    setInterval(refresh, 2500);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.get("/api/detections")
def get_detections() -> JSONResponse:
    if not JSON_LOG.exists():
        return JSONResponse({"events": []})
    events = json.loads(JSON_LOG.read_text(encoding="utf-8"))
    return JSONResponse({"events": events})


@app.get("/api/export/csv")
def export_csv():
    if not CSV_LOG.exists():
        return JSONResponse({"error": "No CSV log generated yet."}, status_code=404)
    return FileResponse(CSV_LOG, filename="indian_anpr_detections.csv", media_type="text/csv")


@app.get("/api/export/json")
def export_json():
    if not JSON_LOG.exists():
        return JSONResponse({"error": "No JSON log generated yet."}, status_code=404)
    return FileResponse(JSON_LOG, filename="indian_anpr_detections.json", media_type="application/json")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
