# Data Governance, Sources & Credits (`DATA.md`)

## Mandatory Rules
1. **Never commit** videos, datasets, plate crops, model weights, or logs.
2. **Never download** any public dataset without first confirming its **exact source URL and license** and getting explicit approval.
3. **Avoid NC (Non-Commercial) and ND (No-Derivatives)** licensed datasets.
4. **Only use footage you own or have explicit permission to process** for training, evaluation, or demos.
5. **Freeze the test split** as SHA-256 hashes only (`training/frozen_test_hashes.json`) — never commit test images.
6. **Synthetic plates (`training/synthetic_plates.py`)** are strictly for **training only** — never for validation or test metrics.
7. **Augmentations** are applied strictly to **training data** — never to validation or test splits.

## Recorded Data Sources

See the full Phase 02 audit (URLs, label schemas, exact 14-class order, per-use rights matrix, flags, citations, and machine-readable template) in [docs/data-register.md](docs/data-register.md) and [docs/data-manifest.template.json](docs/data-manifest.template.json).

| Name | Source | License | Status | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `UVH-26` Dataset (IISc AIM) | `https://huggingface.co/datasets/iisc-aim/UVH-26` | Card/arXiv: `CC BY 4.0`; HF metadata also lists `Apache-2.0` — **verify before download** | **NOT DOWNLOADED — awaiting approval** | 26,646 Bengaluru CCTV frames, 14 vehicle classes (`0: Hatchback` … `13: Other`/`Others`). No plate text, layout, or track IDs. |
| `UVH-26` Checkpoints (IISc AIM) | `https://huggingface.co/iisc-aim/UVH-26` | `Apache-2.0` (combined distribution with Ultralytics governed by **AGPL-3.0**) | **NOT DOWNLOADED — awaiting approval** | `UVH-26-{ST,MV}-YOLOv11-{S,X}.pt` + `uvh_classes.txt`. Vehicle detection only. |
| `IDD` (`indiadrivingdata.org`) | `https://indiadrivingdata.org/` / `https://idd.insaan.iiit.ac.in/` | Academic / **non-commercial research** (portal-gated) | **Rejected / Do not download** | Flagged under NC policy; dashcam road-scene tasks only, no plate text labels. |
| `sanchit2843/Indian_LPR` | `https://github.com/sanchit2843/Indian_LPR` | Dataset **not publicly distributed** | **Blocked / Unavailable** | Withheld pending legality review; do not use unverified mirrors. |
| MoRTH G.S.R. 594(E) / 879(E) | Official Gazette (26 Aug 2021 / 14 Dec 2022) | Public regulation | **Reference only** | BH-series format reference only; check amendments and state rules independently. |
| Synthetic Indian Plates | `training/synthetic_plates.py` (in-repo generator) | AGPL-3.0 (project-generated) | Available (**training only**) | Covers all 36 state/UT codes, Delhi 1–2 digit districts, BH series, one/two line, white/yellow/green/black colors, plus CCTV damages. |

> **Public Indian plate-text dataset gap:** No usable, license-verified, publicly downloadable Indian plate-text OCR dataset was found among the checked first-party releases. Use the authorized local collection workflow for real validation/test/train plate-text data.
