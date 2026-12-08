"""Measures how long each phase of a run takes."""

import csv
import time
from argparse import Namespace
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

RUNS_FILE = Path("output/timing/runs.csv")


class Timer:
    def __init__(self):
        self.seconds: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = time.perf_counter() - start

    @property
    def total(self) -> float:
        return sum(self.seconds.values())

    def print_summary(self):
        if not self.seconds:
            return
        print("\nRunning time")
        for name, seconds in (self.seconds | {"total": self.total}).items():
            label = name.replace("_", " ").capitalize()
            print(f"  {label:<14} {timedelta(seconds=round(seconds))}")

    def save(self, run_name: str, args: Namespace, score_before: float, score_after: float):
        row = {
            "run": run_name,
            "dataset": args.dataset,
            "model": args.model,
            "embedder": args.embedder,
            "auto": args.auto,
            "use_cache": args.use_cache,
            **{f"{name}_s": round(seconds, 1) for name, seconds in self.seconds.items()},
            "total_s": round(self.total, 1),
            "score_before": score_before,
            "score_after": score_after
        }
        RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
        is_new = not RUNS_FILE.exists()
        try:
            with RUNS_FILE.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                if is_new:
                    writer.writeheader()
                writer.writerow(row)
        except PermissionError:
            # Excel locks the file while it is open
            print(f"\nCould not write to {RUNS_FILE.as_posix()}. Is it open in another program? Add this row yourself:")
            print(",".join(str(value) for value in row.values()))
