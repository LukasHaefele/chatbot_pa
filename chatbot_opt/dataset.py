"""Loads the documents and cases of a dataset."""

import json
from dataclasses import dataclass

import dspy


@dataclass
class Dataset:
    corpus: list[str]
    train: list[dspy.Example]
    dev: list[dspy.Example]
    test: list[dspy.Example]


def load_dataset(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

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
