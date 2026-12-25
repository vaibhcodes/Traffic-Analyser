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

| Name | Source | License | Status | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `UVH-26` (IISc AIM) | Bengaluru Safe City / IISc AIM release (Hugging Face) | **Not yet verified** (check model/dataset card before downloading) | **NOT DOWNLOADED — awaiting approval** | Used solely as reference for the 14 Indian vehicle class names (`Three-wheeler`, `Tempo-traveller`, `LCV`, `Mini-bus`, etc.) in `src/detector.py`. |
| Synthetic Indian Plates | `training/synthetic_plates.py` (in-repo generator) | AGPL-3.0 (project-generated) | Available (**training only**) | Covers all 36 state/UT codes, Delhi 1–2 digit districts, BH series, one/two line, white/yellow/green/black colors, plus CCTV damages. |
