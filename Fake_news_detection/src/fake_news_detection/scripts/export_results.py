"""Export experiment metrics into a paper-ready summary."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    metrics_path = Path("outputs/metrics/research_summary.json")
    if not metrics_path.exists():
        raise FileNotFoundError("Run experiments before exporting results.")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    lines = ["# Research Results Summary", ""]
    for name, values in metrics.items():
        lines.append(f"## {name}")
        for key, value in values.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/results_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
