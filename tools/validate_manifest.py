"""Validate a machine-readable NumberNetra data/rights manifest JSON file.

Enforces:
  - Required provenance fields (publisher, url, version_or_revision, license, citation, checksum).
  - Separate permission tracking for training, private_evaluation, example_frame_display,
    weight_redistribution, and public_video_publication.
  - Rejection of NC / ND licenses when approval_status is 'approved'.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

REQUIRED_ARTIFACT_FIELDS = (
    "id",
    "kind",
    "publisher",
    "url",
    "version_or_revision",
    "label_schema",
    "geography",
    "camera_view",
    "split_policy",
    "license_spdx",
    "license_url",
    "restrictions",
    "citation",
    "checksum_sha256",
    "approval_status",
    "uses",
)

REQUIRED_USES = (
    "training",
    "private_evaluation",
    "example_frame_display",
    "weight_redistribution",
    "public_video_publication",
)

VALID_STATUSES = frozenset({"pending", "approved", "rejected", "reference_only", "unavailable"})
VALID_USE_STATES = frozenset({"pending", "allowed", "disallowed", "n/a", "unavailable"})
NC_ND_RE = re.compile(r"\b(NC|ND|NON-COMMERCIAL|NO-DERIVATIVES)\b", re.IGNORECASE)


def validate_data_manifest(data: dict[str, Any]) -> dict[str, Any]:
    """Validate manifest structure and NC/ND governance rules."""
    if not isinstance(data, dict):
        raise TypeError("Manifest root must be a JSON object.")
    if data.get("schema") != "numbernetra-data-manifest-v1":
        raise ValueError(f"Unsupported manifest schema: {data.get('schema')!r}.")

    policy = data.get("policy") or {}
    allow_nc = bool(policy.get("allow_nc_licenses", False))
    allow_nd = bool(policy.get("allow_nd_licenses", False))

    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("Manifest 'artifacts' must be a non-empty list.")

    for art in artifacts:
        if not isinstance(art, dict):
            raise TypeError("Each artifact entry must be a JSON object.")
        missing = [k for k in REQUIRED_ARTIFACT_FIELDS if k not in art]
        if missing:
            raise ValueError(f"Artifact {art.get('id', '<unknown>')} missing required fields: {missing}.")

        status = str(art["approval_status"]).lower()
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Artifact {art['id']} has invalid approval_status '{art['approval_status']}'. "
                f"Expected one of {sorted(VALID_STATUSES)}."
            )

        uses = art["uses"]
        if not isinstance(uses, dict):
            raise TypeError(f"Artifact {art['id']} 'uses' must be an object.")
        missing_uses = [u for u in REQUIRED_USES if u not in uses]
        if missing_uses:
            raise ValueError(f"Artifact {art['id']} 'uses' missing required keys: {missing_uses}.")
        for use_key, use_val in uses.items():
            if str(use_val).lower() not in VALID_USE_STATES:
                raise ValueError(
                    f"Artifact {art['id']} uses.{use_key} has invalid value '{use_val}'."
                )

        lic = str(art["license_spdx"])
        if status == "approved" and NC_ND_RE.search(lic):
            is_nc = bool(re.search(r"\b(NC|NON-COMMERCIAL)\b", lic, re.IGNORECASE))
            is_nd = bool(re.search(r"\b(ND|NO-DERIVATIVES)\b", lic, re.IGNORECASE))
            if (is_nc and not allow_nc) or (is_nd and not allow_nd):
                raise ValueError(
                    f"Artifact {art['id']} has NC/ND license '{lic}' which is prohibited "
                    "from approval under project rules."
                )

    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate NumberNetra data manifest JSON")
    parser.add_argument("manifest", help="Path to data manifest JSON file")
    args = parser.parse_args()
    data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    validate_data_manifest(data)
    print(f"Manifest valid: {args.manifest}")


if __name__ == "__main__":
    main()
