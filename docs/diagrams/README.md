# NumberNetra Diagrams

Editable Mermaid sources and accessible dark-backdrop SVG renders (legible on both GitHub light and dark themes) generated from the actual codebase:

| Diagram | Editable Source | Rendered SVG | Purpose |
| :--- | :--- | :--- | :--- |
| **A. Runtime Architecture** | [`runtime-architecture.mmd`](runtime-architecture.mmd) | [`runtime-architecture.svg`](runtime-architecture.svg) | End-to-end inference, separated SQLite/FastAPI vs composited OpenCV video paths, and the private-to-public redaction boundary (`[PLANNED]` items marked). |
| **B. Track Decision Flow** | [`decision-flow.mmd`](decision-flow.mmd) | [`decision-flow.svg`](decision-flow.svg) | Unified `decide_track_status()` rules across live updates, stale close, and EOF. Format-valid text is never a shortcut to `LOCKED`. |
| **C. Training & Evaluation** | [`training-eval-flow.mmd`](training-eval-flow.mmd) | [`training-eval-flow.svg`](training-eval-flow.svg) | Detector-independent human labels per task, leakage-free union-find splits, validation selection, and single frozen test report. |

## Public Replay Screenshot Gallery

**Status: intentionally absent (`NOT GENERATED`).**

`dashboard-overview.png`, `zone-entry.png`, `evidence-sequence.png`, and `review-case.png` will only be exported from approved, redacted replay frames after authorized Indian footage, trained weights, and ML runtimes are available. Architecture diagrams are never presented as model output.
