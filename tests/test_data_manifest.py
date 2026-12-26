"""Unit tests for the Phase 02 data-manifest template and governance validator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.validate_manifest import validate_data_manifest

TEMPLATE_PATH = Path("docs/data-manifest.template.json")


def test_template_manifest_passes_schema_validation() -> None:
    data = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    validated = validate_data_manifest(data)
    assert validated["schema"] == "numbernetra-data-manifest-v1"
    art = validated["artifacts"][0]
    assert art["id"] == "uvh26_dataset_v1"
    assert len(art["label_schema"]) == 14
    assert art["capabilities"]["plate_text"] is False
    assert art["capabilities"]["persistent_track_ids"] is False
    assert art["checksum_sha256"] == "not received"
    assert set(art["uses"]) == {
        "training",
        "private_evaluation",
        "example_frame_display",
        "weight_redistribution",
        "public_video_publication",
    }


def test_manifest_rejects_nc_or_nd_license_when_approved() -> None:
    data = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    data["artifacts"][0]["license_spdx"] = "CC-BY-NC-4.0"
    data["artifacts"][0]["approval_status"] = "approved"
    with pytest.raises(ValueError, match="NC/ND"):
        validate_data_manifest(data)

    data["artifacts"][0]["license_spdx"] = "CC-BY-ND-4.0"
    with pytest.raises(ValueError, match="NC/ND"):
        validate_data_manifest(data)


def test_manifest_rejects_missing_use_rights_or_bad_status() -> None:
    data = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    del data["artifacts"][0]["uses"]["public_video_publication"]
    with pytest.raises(ValueError, match="uses"):
        validate_data_manifest(data)

    data = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    data["artifacts"][0]["approval_status"] = "yolo_approved"
    with pytest.raises(ValueError, match="approval_status"):
        validate_data_manifest(data)
