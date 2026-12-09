"""Adds rows to the CSV files in the output folder."""

import csv
from argparse import Namespace
from pathlib import Path


def run_settings(run_name: str, args: Namespace) -> dict:
    return {
        "run": run_name,
        "dataset": args.dataset,
        "model": args.model,
        "embedder": args.embedder,
        "auto": args.auto,
        "use_cache": args.use_cache
    }


def add_rows(file: Path, rows: list[dict]):
    file.parent.mkdir(parents=True, exist_ok=True)
    is_new = not file.exists()
    try:
        with file.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            if is_new:
                writer.writeheader()
            writer.writerows(rows)
    except PermissionError:
        # Excel locks the file while it is open
        print(f"\nCould not write to {file.as_posix()}. Is it open in another program? Add this yourself:")
        for row in rows:
            print(",".join(str(value) for value in row.values()))
