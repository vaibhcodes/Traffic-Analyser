"""Generate accessible, high-contrast SVG diagrams matching NumberNetra's palette.

Palette: Navy #0B1320 | Cyan #43D9D0 | Blue #549BFF | Mint #34D399 | Amber #F6BD56 | Coral #FB7185.
Each SVG includes <title>, <desc>, explicit dark backdrop (legible on both light and dark GitHub themes),
and crisp directional arrows.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path("docs/diagrams")


def _rect_node(x: int, y: int, w: int, h: int, title: str, sub: str, stroke: str, fill: str = "#111E33") -> str:
    cx = x + w // 2
    t_y = y + (h // 2 - 4 if sub else h // 2 + 5)
    parts = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2"/>',
        f'<text x="{cx}" y="{t_y}" text-anchor="middle" fill="#F2F4F8" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">{escape(title)}</text>',
    ]
    if sub:
        parts.append(
            f'<text x="{cx}" y="{y + h // 2 + 15}" text-anchor="middle" fill="#B8C4D4" font-family="Segoe UI, Arial, sans-serif" font-size="11">{escape(sub)}</text>'
        )
    return "\n  ".join(parts)


def _arrow(x1: int, y1: int, x2: int, y2: int, color: str = "#43D9D0", label: str = "") -> str:
    mid_x, mid_y = (x1 + x2) // 2, (y1 + y2) // 2
    out = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2" marker-end="url(#arr)"/>'
    if label:
        out += f'\n  <text x="{mid_x + 6}" y="{mid_y - 4}" fill="#F6BD56" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="600">{escape(label)}</text>'
    return out


def _wrap_svg(title: str, desc: str, w: int, h: int, body: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t d">
  <title id="t">{escape(title)}</title>
  <desc id="d">{escape(desc)}</desc>
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#43D9D0"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#0B1320" stroke="#253650" stroke-width="2"/>
  <text x="28" y="34" fill="#43D9D0" font-family="Segoe UI, Arial, sans-serif" font-size="17" font-weight="700">{escape(title)}</text>
  <text x="28" y="54" fill="#9BB0C9" font-family="Segoe UI, Arial, sans-serif" font-size="11">{escape(desc)}</text>
  {body}
</svg>
"""


def build_runtime_svg() -> str:
    body = [
        # Core inference chain (top row)
        _rect_node(28, 84, 175, 58, "Authorized Video", "PTS / Wall Clock", "#43D9D0"),
        _rect_node(228, 84, 185, 58, "Vehicle + BoT-SORT", "src/detector.py", "#549BFF"),
        _rect_node(438, 84, 170, 58, "Monitoring Zone", "config.yaml", "#43D9D0"),
        _rect_node(633, 84, 180, 58, "Plate Detector (2-cls)", "1-line / 2-line", "#549BFF"),
        _rect_node(838, 84, 170, 58, "1-to-1 Assignment", "NMS Dedup", "#43D9D0"),
        _arrow(203, 113, 228, 113),
        _arrow(413, 113, 438, 113),
        _arrow(608, 113, 633, 113),
        _arrow(813, 113, 838, 113),
        # Second row: preprocess -> OCR -> voting
        _rect_node(228, 178, 185, 58, "Layout Preprocessing", "Defaults OFF; 2-line split", "#43D9D0"),
        _rect_node(458, 178, 185, 58, "OCR Engine (Fail-Fast)", "PP-OCRv5 Mobile", "#549BFF"),
        _rect_node(688, 178, 200, 58, "Track Voting", "Shared decide_track_status()", "#34D399"),
        _arrow(923, 142, 923, 160),
        '<line x1="923" y1="160" x2="320" y2="160" stroke="#43D9D0" stroke-width="2"/>',
        _arrow(320, 160, 320, 178),
        _arrow(413, 207, 458, 207),
        _arrow(643, 207, 688, 207),
        # Private path box
        '<rect x="28" y="274" width="465" height="175" rx="10" fill="#0E1A2B" stroke="#549BFF" stroke-dasharray="6,4" stroke-width="1.5"/>',
        '<text x="44" y="296" fill="#549BFF" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">PRIVATE LOCAL PATH (SQLite / FastAPI — Gitignored)</text>',
        _rect_node(48, 312, 195, 54, "SQLite EventStore", "WAL + run_id + retention", "#549BFF"),
        _rect_node(273, 312, 195, 54, "FastAPI (127.0.0.1)", "Bearer Header Only", "#549BFF"),
        _rect_node(48, 380, 195, 54, "Geometry Sidecar", "eval/matching.py", "#549BFF"),
        _rect_node(273, 380, 195, 54, "Pass-A Private Trace", "SHA-256 Bound", "#549BFF"),
        _arrow(243, 339, 273, 339),
        # Redaction boundary + public OpenCV path
        '<rect x="520" y="274" width="488" height="175" rx="10" fill="#1E170A" stroke="#F6BD56" stroke-dasharray="6,4" stroke-width="1.5"/>',
        '<text x="536" y="296" fill="#F6BD56" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">PRIVATE-TO-PUBLIC BOUNDARY &amp; OPENCV VIDEO PATH</text>',
        _rect_node(540, 312, 205, 54, "Auth &amp; Whole-Frame Mask", "src/public_export.py", "#F6BD56", "#2A2010"),
        _rect_node(775, 312, 210, 54, "Opaque IDs &amp; States", "LOCKED_MASKED", "#F6BD56", "#2A2010"),
        _rect_node(540, 380, 205, 54, "1920x1080 Dashboard", "src/dashboard.py", "#34D399", "#0E2920"),
        _rect_node(775, 380, 210, 54, "Public MP4 [PLANNED]", "H.264 / ffmpeg", "#34D399", "#0E2920"),
        _arrow(745, 339, 775, 339),
        _arrow(880, 366, 880, 374),
        _arrow(745, 407, 775, 407),
        # Arrows from voting to private & boundary
        _arrow(720, 236, 145, 312),
        _arrow(788, 236, 370, 380),
        _arrow(468, 407, 540, 339),
    ]
    return _wrap_svg(
        "NumberNetra — Runtime Architecture (Diagram A)",
        "Separates private SQLite/FastAPI path from redacted composited OpenCV video export.",
        1036,
        476,
        "\n  ".join(body),
    )


def build_decision_svg() -> str:
    body = [
        _rect_node(340, 82, 280, 52, "Observation / Close / EOF", "Unified decide_track_status()", "#43D9D0"),
        _rect_node(340, 160, 280, 52, "Any usable observations?", "Repeated frames excluded", "#549BFF"),
        _rect_node(40, 160, 220, 52, "NO_READ", "reason: no_observations", "#FB7185", "#351520"),
        _rect_node(340, 238, 280, 52, "Indian format valid?", "<=2 edits; raw kept", "#549BFF"),
        _rect_node(680, 238, 240, 52, "REVIEW", "invalid_indian_format", "#F6BD56", "#2E230F"),
        _rect_node(340, 316, 280, 52, "Distinct reads >= min?", "NEVER shortcut by format", "#549BFF"),
        _rect_node(680, 316, 240, 52, "REVIEW", "insufficient_evidence", "#F6BD56", "#2E230F"),
        _rect_node(340, 394, 280, 52, "Agreement &amp; Score OK?", "min_agreement + lock_conf", "#549BFF"),
        _rect_node(680, 394, 240, 52, "REVIEW", "weak_or_conflicting", "#F6BD56", "#2E230F"),
        _rect_node(340, 474, 280, 52, "LOCKED", "consensus_met (no bypass)", "#34D399", "#0E2920"),
        _rect_node(40, 474, 220, 52, "1 Final Event / Track", "Stale close &amp; EOF reconciled", "#43D9D0"),
        _arrow(480, 134, 480, 160),
        _arrow(340, 186, 260, 186, "#FB7185", "No"),
        _arrow(480, 212, 480, 238, "#43D9D0", "Yes"),
        _arrow(620, 264, 680, 264, "#F6BD56", "No"),
        _arrow(480, 290, 480, 316, "#43D9D0", "Yes"),
        _arrow(620, 342, 680, 342, "#F6BD56", "No"),
        _arrow(480, 368, 480, 394, "#43D9D0", "Yes"),
        _arrow(620, 420, 680, 420, "#F6BD56", "No"),
        _arrow(480, 446, 480, 474, "#34D399", "Yes"),
        _arrow(340, 500, 260, 500),
        _arrow(150, 212, 150, 474),
    ]
    return _wrap_svg(
        "NumberNetra — Track Decision Flow (Diagram B)",
        "No threshold relaxation on close or EOF; format-valid text never shortcuts to LOCKED.",
        960,
        556,
        "\n  ".join(body),
    )


def build_training_svg() -> str:
    body = [
        _rect_node(28, 88, 210, 56, "Authorized Footage", "Excl. reference video", "#43D9D0"),
        _rect_node(268, 88, 220, 56, "Frame Sampling", "Detector-independent", "#43D9D0"),
        _rect_node(518, 88, 220, 56, "Human Ground Truth", "numbernetra-gt-v1", "#43D9D0"),
        _arrow(238, 116, 268, 116),
        _arrow(488, 116, 518, 116),
        # Task-specific labels
        _rect_node(28, 182, 185, 56, "Vehicle Boxes", "Full-frame classes", "#549BFF"),
        _rect_node(233, 182, 185, 56, "Plate Boxes + Layout", "1-line / 2-line", "#549BFF"),
        _rect_node(438, 182, 185, 56, "Plate Text + QA", "0/O &amp; 1/I reconciled", "#549BFF"),
        _rect_node(643, 182, 185, 56, "Video Track IDs", "first/last, bbox, light", "#549BFF"),
        _arrow(628, 144, 530, 182),
        # Union-find split
        _rect_node(220, 276, 420, 56, "Leakage-Free Union-Find Split", "Group by plate + video + session; unknown isolated", "#43D9D0"),
        _arrow(120, 238, 300, 276),
        _arrow(325, 238, 380, 276),
        _arrow(530, 238, 480, 276),
        _arrow(735, 238, 560, 276),
        # 3 splits
        _rect_node(28, 368, 240, 56, "TRAIN Split", "+ Synthetic Aug (train only)", "#F6BD56", "#2E230F"),
        _rect_node(308, 368, 240, 56, "VAL Split", "Original pixels only", "#F6BD56", "#2E230F"),
        _rect_node(588, 368, 240, 56, "FROZEN TEST Split", "Aggregate SHA-256 manifest", "#F6BD56", "#2E230F"),
        _arrow(320, 332, 148, 368),
        _arrow(430, 332, 428, 368),
        _arrow(540, 332, 708, 368),
        # Selection & single frozen test report
        _rect_node(28, 458, 240, 56, "Train Models [PLANNED]", "GPU + approved data", "#F6BD56", "#2E230F"),
        _rect_node(308, 458, 240, 56, "Validation Selection", "Never tune on test", "#34D399", "#0E2920"),
        _rect_node(588, 458, 240, 56, "Single Frozen Eval", "matching.py -&gt; run_eval.py", "#34D399", "#0E2920"),
        _arrow(148, 424, 148, 458),
        _arrow(428, 424, 428, 458),
        _arrow(708, 424, 708, 458),
        _arrow(268, 486, 308, 486),
        _arrow(548, 486, 588, 486),
    ]
    return _wrap_svg(
        "NumberNetra — Training &amp; Evaluation Pipeline (Diagram C)",
        "Human ground truth -> task labels -> leakage-free splits -> validation selection -> frozen test.",
        860,
        544,
        "\n  ".join(body),
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "runtime-architecture.svg").write_text(build_runtime_svg(), encoding="utf-8")
    (OUT_DIR / "decision-flow.svg").write_text(build_decision_svg(), encoding="utf-8")
    (OUT_DIR / "training-eval-flow.svg").write_text(build_training_svg(), encoding="utf-8")
    print("Generated 3 accessible SVG diagrams under docs/diagrams/")


if __name__ == "__main__":
    main()
