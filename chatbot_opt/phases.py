"""The phases of a run: evaluating and optimizing the chatbot."""

import dspy

from chatbot_opt.scoring import rag_metric

# Keeps the requests in the same order, because an answer from Ollama can depend slightly on the requests before it
NUM_THREADS = 1
# Only answers at least this good become examples in the prompt. Without it, DSPy keeps every answer that scores above 0
DEMO_THRESHOLD = 0.8


def evaluate(chatbot: dspy.Module, cases: list[dspy.Example], save_to: str | None = None):
    evaluator = dspy.Evaluate(devset=cases, metric=rag_metric, num_threads=NUM_THREADS, display_progress=True, save_as_json=save_to)
    return evaluator(chatbot)


def optimize(chatbot: dspy.Module, train: list[dspy.Example], dev: list[dspy.Example], auto: str) -> dspy.Module:
    optimizer = dspy.MIPROv2(
        metric=rag_metric,
        auto=auto,
        num_threads=NUM_THREADS,
        # The dataset has no reasoning, sources or answer to show, so these demos would only say "Not supplied"
        max_labeled_demos=0,
        metric_threshold=DEMO_THRESHOLD
    )
    return optimizer.compile(chatbot, trainset=train, valset=dev)
