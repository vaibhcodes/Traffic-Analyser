"""Validation tests for Phase 16 editable Mermaid sources & accessible SVG diagrams."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

DIAGRAM_DIR = Path("docs/diagrams")
NAMES = ("runtime-architecture", "decision-flow", "training-eval-flow")


def test_mermaid_sources_exist_and_cover_required_contracts() -> None:
    for name in NAMES:
        p = DIAGRAM_DIR / f"{name}.mmd"
        assert p.exists(), f"Missing {p}"
        txt = p.read_text(encoding="utf-8")
        assert "flowchart TD" in txt

    arch = (DIAGRAM_DIR / "runtime-architecture.mmd").read_text(encoding="utf-8")
    assert "Redaction Boundary" in arch
    assert "SQLite" in arch and "OpenCV" in arch
    assert "PLANNED" in arch

    dec = (DIAGRAM_DIR / "decision-flow.mmd").read_text(encoding="utf-8")
    assert "NO_READ" in dec and "REVIEW" in dec and "LOCKED" in dec
    assert "NO threshold relaxation" in dec
    assert "insufficient_evidence" in dec

    tr = (DIAGRAM_DIR / "training-eval-flow.mmd").read_text(encoding="utf-8")
    assert "Union-Find" in tr and "FROZEN TEST" in tr and "Train Only" in tr


def test_svg_diagrams_are_valid_accessible_xml_with_palette() -> None:
    for name in NAMES:
        svg = DIAGRAM_DIR / f"{name}.svg"
        assert svg.exists(), f"Missing {svg}"
        raw = svg.read_text(encoding="utf-8")
        assert "#0B1320" in raw and "#43D9D0" in raw
        root = ET.fromstring(raw)
        tags = {el.tag.split("}")[-1] for el in root.iter()}
        assert "title" in tags and "desc" in tags


def test_no_fabricated_replay_screenshots_committed() -> None:
    for forbidden in (
        "dashboard-overview.png",
        "zone-entry.png",
        "evidence-sequence.png",
        "review-case.png",
    ):
        assert not (DIAGRAM_DIR / forbidden).exists()
