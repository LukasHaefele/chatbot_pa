"""The phases of a run: evaluating and optimizing the chatbot."""

import dspy

from chatbot_opt.scoring import rag_metric


def evaluate(chatbot: dspy.Module, cases: list[dspy.Example], save_to: str | None = None):
    evaluator = dspy.Evaluate(devset=cases, metric=rag_metric, num_threads=4, display_progress=True, save_as_json=save_to)
    return evaluator(chatbot)


def optimize(chatbot: dspy.Module, train: list[dspy.Example], dev: list[dspy.Example], auto: str) -> dspy.Module:
    optimizer = dspy.MIPROv2(metric=rag_metric, auto=auto)
    return optimizer.compile(chatbot, trainset=train, valset=dev)
