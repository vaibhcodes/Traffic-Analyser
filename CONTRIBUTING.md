# Contributing to NumberNetra

Thank you for contributing to **NumberNetra** (Indian number plate recognition for authorized CCTV footage).

## Rules
1. **Truthfulness:** Never invent, hardcode, or mock plate readings, evaluation metrics, or screenshots. If something has not been run, write `not measured`.
2. **Fail-Fast:** Never silently fall back to another model, tracker, or OCR backend. Raise a clear error instead.
3. **Test-Driven Fixes:** Every bug fix must include a test that fails before the fix and passes after.
4. **Data & Media Hygiene:** Never commit videos, datasets, plate crops, model weights, mock screenshots, or logs. Only use authorized footage.
5. **Eval Split Integrity:** Keep validation and frozen test splits strictly separate; never tune thresholds on test videos.
6. **Public Datasets:** Check and record first-party source URLs and licenses in [DATA.md](DATA.md) and [docs/data-register.md](docs/data-register.md); avoid NC or ND licensed datasets.
7. **Privacy-Safe Exports:** Public exports must pass `src/public_export.py` authorization and whole-frame redaction checks.

## Local Checks (Python 3.11)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check .
pytest -v
python tools/extract_crops.py --help
python tools/validate_manifest.py docs/data-manifest.template.json
python tools/preflight.py --config config.yaml --mode full_anpr
```

## License
By submitting a pull request, you agree that your contribution is licensed under **GNU AGPL-3.0** (matching [LICENSE](LICENSE)).
