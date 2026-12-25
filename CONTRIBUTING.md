# Contributing

Thank you for contributing to this Indian ANPR project!

## Rules
1. **Truthfulness:** Never invent, hardcode, or mock plate readings, evaluation metrics, or screenshots. If a metric has not been run, write `not measured`.
2. **Fail-Fast:** Never silently fall back to another model, tracker, or OCR backend. Raise a clear error instead.
3. **Test-Driven Fixes:** Every bug fix must include a test that fails before the fix and passes after.
4. **Data & Media Hygiene:** Never commit videos, datasets, plate crops, model weights, mock screenshots, or logs. Only use authorized footage for training, evaluation, or demos.
5. **Eval Split Integrity:** Keep validation and test videos strictly separate; never tune thresholds on test videos.
6. **Public Datasets:** Document source and license in `DATA.md` and avoid NC or ND licensed datasets.

## Local Checks
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check --exclude "*.ipynb" .
pytest -v
python tools/extract_crops.py --help
```

## License
By submitting a pull request, you agree that your contribution is licensed under **GNU AGPL-3.0** (matching `LICENSE`).
