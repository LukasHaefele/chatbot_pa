"""Lists and loads the files in the datasets folder."""

import json
from dataclasses import dataclass
from pathlib import Path

import dspy

DATASETS_FOLDER = Path("datasets")


class DatasetError(Exception):
    """A dataset file is missing or is not valid JSON."""


@dataclass
class Dataset:
    corpus: list[str]
    train: list[dspy.Example]
    dev: list[dspy.Example]
    test: list[dspy.Example]


def list_datasets() -> list[str]:
    return sorted(path.stem for path in DATASETS_FOLDER.glob("*.json"))


def load_dataset(name: str) -> Dataset:
    path = DATASETS_FOLDER / f"{name}.json"
    if not path.exists():
        available = ", ".join(list_datasets()) or "none"
        raise DatasetError(f"There is no file {path.as_posix()}. Available datasets: {available}")

    try:
        raw_data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise DatasetError(f"{path.as_posix()} is not a valid JSON file: {error}") from error

    splits = {"train": [], "dev": [], "test": []}
    for case in raw_data["cases"]:
        example = dspy.Example(
            id = case["id"],
            question = case["question"],
            language = case["language"],
            answerable = case["answerable"],
            expected_sources = case["expected_sources"],
            expected_answer_points = case["expected_answer_points"]
        ).with_inputs("question")

        splits[case["suggested_split"]].append(example)

    corpus = [
        f"[{doc['id']}] {doc['title']}:\n{doc['content']}" for doc in raw_data["documents"]
    ]

    return Dataset(corpus=corpus, train=splits["train"], dev=splits["dev"], test=splits["test"])
