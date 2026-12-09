"""Measures how long each phase of a run takes."""

import time
from argparse import Namespace
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

from chatbot_opt.csv_files import add_rows, run_settings

RUNS_FILE = Path("output/timing/runs.csv")


class Timer:
    def __init__(self):
        self.seconds: dict[str, float] = {}
        self.current = ""

    @contextmanager
    def phase(self, name: str):
        self.current = name
        start = time.perf_counter()
        try:
            yield
        finally:
            # Added up, because the warm-up happens twice
            self.seconds[name] = self.seconds.get(name, 0) + time.perf_counter() - start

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
        add_rows(RUNS_FILE, [{
            **run_settings(run_name, args),
            **{f"{name}_s": round(seconds, 1) for name, seconds in self.seconds.items()},
            "total_s": round(self.total, 1),
            "score_before": score_before,
            "score_after": score_after
        }])
