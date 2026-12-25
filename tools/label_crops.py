"""Human-in-the-loop labeling tool + Label Studio import/export for Indian plate crops.

Pre-fills the OCR guess for each crop from `manifest.csv`, requires explicit human
confirmation for EVERY label, and supports marking crops as "unreadable".

Subcommands:
  interactive   Prompt crop-by-crop in terminal, requiring explicit confirmation.
  export-ls     Export Label Studio JSON tasks pre-filled with OCR guesses as predictions.
  import-ls     Import human-confirmed Label Studio annotations back into labels.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.indian_plates import clean_plate_text

LABEL_FIELDS = [
    "filename",
    "video",
    "camera",
    "track_id",
    "frame",
    "plate_category",
    "one_or_two_line",
    "ocr_guess",
    "label",
    "confirmed",
]

UNREADABLE_TOKENS = frozenset({"u", "unreadable", "-"})


def load_manifest(manifest_csv: str | Path) -> list[dict[str, str]]:
    with open(manifest_csv, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def confirm_label_input(ocr_guess: str, user_input: str) -> tuple[str, bool]:
    """Resolve user confirmation input into (normalized_label_or_unreadable, confirmed).

    Rules:
      - Empty input with an OCR guess confirms the OCR guess (explicit Enter pressed).
      - 'u', 'unreadable', or '-' marks the crop as 'unreadable' (confirmed=True).
      - Empty input with NO guess keeps it unconfirmed ('', False).
      - Any other text overrides the guess with the cleaned uppercase text (confirmed=True).
    """
    raw = user_input.strip()
    if raw.lower() in UNREADABLE_TOKENS:
        return "unreadable", True
    if raw == "":
        cleaned_guess = clean_plate_text(ocr_guess)
        if cleaned_guess:
            return cleaned_guess, True
        return "", False
    cleaned = clean_plate_text(raw)
    if not cleaned:
        return "unreadable", True
    return cleaned, True


def run_interactive_labeling(
    manifest_csv: str,
    out_csv: str,
    ocr_guesses_json: str | None = None,
) -> int:
    rows = load_manifest(manifest_csv)
    guesses: dict[str, str] = {}
    if ocr_guesses_json and Path(ocr_guesses_json).exists():
        guesses = json.loads(Path(ocr_guesses_json).read_text(encoding="utf-8"))

    labeled: list[dict[str, Any]] = []
    print(f"Interactive confirmation for {len(rows)} crops.")
    print("Enter = confirm guess | text = override | 'u' or '-' = unreadable | 'q' = save & quit\n")

    for row in rows:
        fname = row["filename"]
        guess = guesses.get(fname, row.get("ocr_guess", ""))
        prompt = f"[{fname}] guess='{guess}' (Enter=confirm, text=override, u=unreadable, q=quit): "
        ans = input(prompt)
        if ans.strip().lower() == "q":
            break
        label, confirmed = confirm_label_input(guess, ans)
        if not confirmed:
            print("  Skipped (unconfirmed — empty guess).")
            continue
        labeled.append(
            {
                "filename": fname,
                "video": row.get("video", ""),
                "camera": row.get("camera", ""),
                "track_id": row.get("track_id", ""),
                "frame": row.get("frame", ""),
                "plate_category": row.get("plate_category", "PRIVATE"),
                "one_or_two_line": row.get("one_or_two_line", "one"),
                "ocr_guess": guess,
                "label": label,
                "confirmed": "true",
            }
        )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        writer.writerows(labeled)
    print(f"Wrote {len(labeled)} confirmed labels to {out_path}")
    return len(labeled)


def export_label_studio_tasks(
    manifest_csv: str,
    out_json: str,
    image_url_prefix: str = "/data/local-files/?d=datasets/indian_ocr/crops/",
    ocr_guesses_json: str | None = None,
) -> Path:
    """Export Label Studio JSON tasks with OCR guess as pre-filled prediction (requires human review)."""
    rows = load_manifest(manifest_csv)
    guesses: dict[str, str] = {}
    if ocr_guesses_json and Path(ocr_guesses_json).exists():
        guesses = json.loads(Path(ocr_guesses_json).read_text(encoding="utf-8"))

    tasks: list[dict[str, Any]] = []
    for row in rows:
        fname = row["filename"]
        guess = guesses.get(fname, row.get("ocr_guess", ""))
        task: dict[str, Any] = {
            "data": {
                "image": f"{image_url_prefix}{fname}",
                "filename": fname,
                "video": row.get("video", ""),
                "camera": row.get("camera", ""),
                "track_id": row.get("track_id", ""),
                "frame": row.get("frame", ""),
                "plate_category": row.get("plate_category", "PRIVATE"),
                "one_or_two_line": row.get("one_or_two_line", "one"),
                "ocr_guess": guess,
            },
            "predictions": [],
        }
        if guess:
            task["predictions"].append(
                {
                    "model_version": "ocr_prefill",
                    "result": [
                        {
                            "from_name": "plate_text",
                            "to_name": "image",
                            "type": "textarea",
                            "value": {"text": [guess]},
                        }
                    ],
                }
            )
        tasks.append(task)

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    print(f"Exported {len(tasks)} Label Studio tasks to {out_path}")
    return out_path


def import_label_studio_annotations(
    ls_export_json: str,
    out_csv: str,
) -> int:
    """Import confirmed Label Studio annotations into labels.csv (unannotated tasks skipped)."""
    tasks = json.loads(Path(ls_export_json).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    for task in tasks:
        annotations = task.get("annotations") or []
        if not annotations:
            # Never auto-accept predictions without a human annotation!
            continue
        latest = annotations[-1]
        if latest.get("was_cancelled"):
            continue
        data = task.get("data", {})
        text_val = ""
        is_unreadable = False
        for item in latest.get("result", []):
            if item.get("from_name") == "unreadable" and item.get("value", {}).get("choices"):
                is_unreadable = True
            if item.get("from_name") == "plate_text":
                txts = item.get("value", {}).get("text") or []
                if txts:
                    text_val = str(txts[0])

        if is_unreadable or text_val.strip().lower() in UNREADABLE_TOKENS:
            label = "unreadable"
        else:
            label = clean_plate_text(text_val)
            if not label:
                continue

        rows.append(
            {
                "filename": data.get("filename", ""),
                "video": data.get("video", ""),
                "camera": data.get("camera", ""),
                "track_id": data.get("track_id", ""),
                "frame": data.get("frame", ""),
                "plate_category": data.get("plate_category", "PRIVATE"),
                "one_or_two_line": data.get("one_or_two_line", "one"),
                "ocr_guess": data.get("ocr_guess", ""),
                "label": label,
                "confirmed": "true",
            }
        )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Imported {len(rows)} human-confirmed labels to {out_path}")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Human-confirmed plate labeling tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_int = sub.add_parser("interactive", help="Confirm OCR guesses interactively")
    p_int.add_argument("--manifest", required=True)
    p_int.add_argument("--out", required=True)
    p_int.add_argument("--ocr-guesses", default=None)

    p_exp = sub.add_parser("export-ls", help="Export Label Studio JSON tasks")
    p_exp.add_argument("--manifest", required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--ocr-guesses", default=None)
    p_exp.add_argument("--url-prefix", default="/data/local-files/?d=datasets/indian_ocr/crops/")

    p_imp = sub.add_parser("import-ls", help="Import human-confirmed Label Studio JSON export")
    p_imp.add_argument("--input", required=True)
    p_imp.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "interactive":
        run_interactive_labeling(args.manifest, args.out, args.ocr_guesses)
    elif args.cmd == "export-ls":
        export_label_studio_tasks(args.manifest, args.out, args.url_prefix, args.ocr_guesses)
    elif args.cmd == "import-ls":
        import_label_studio_annotations(args.input, args.out)


if __name__ == "__main__":
    main()
