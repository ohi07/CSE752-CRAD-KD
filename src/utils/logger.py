from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict


class ExperimentLogger:
    """Lightweight CSV and JSONL logger for training and evaluation metrics."""

    def __init__(self, log_dir: str | Path, run_name: str) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / f"{run_name}_epochs.csv"
        self.jsonl_path = self.log_dir / f"{run_name}_events.jsonl"
        self._csv_header_written = self.csv_path.exists()

    def log_epoch(self, metrics: Dict[str, Any]) -> None:
        """Append one epoch's scalar metrics to CSV and JSONL."""
        write_header = not self._csv_header_written
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
            if write_header:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(metrics)

        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")

    def save_summary(self, summary: Dict[str, Any], filename: str = "summary.json") -> Path:
        """Write final summary dictionary as formatted JSON."""
        out_path = self.log_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return out_path
