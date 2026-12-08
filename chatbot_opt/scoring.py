"""Scores the chatbot's answers."""

import dspy
from typing import Literal


class GradeAnswerPoints(dspy.Signature):
    """Check which expected answer points are covered by the predicted answer."""
    question: str = dspy.InputField()
    predicted_answer: str = dspy.InputField()
    expected_points: list[str] = dspy.InputField()
    covered_points_count: int = dspy.OutputField(desc="Number of expected_points accurately present in predicted_answer")
    detected_language: Literal["de", "en"] = dspy.OutputField(desc="Language of predicted_answer: 'de' for German, 'en' for English")

judge = dspy.Predict(GradeAnswerPoints)


def rag_metric(example: dspy.Example, pred: dspy.Prediction, trace=None) -> float:
    """Custom metric function. Calculates a score for the prediction based on the language used and the answerable value, both weighed as absolutes, as well as the referenced sources and the covered points.

    Args:
        example (dspy.Example): The example variable serving as ground truth
        pred (dspy.Prediction): The llms answer to the question.
        trace (_type_, optional): The final calculated Score.

    Returns:
        float: _description_
    """

    answerable_score = 1.0  if bool(pred.answerable) == bool(example.answerable) else 0.0
    source_score = 0.0
    point_score = 0.0
    correct_count = 0.0
    incorrect_count = 0.0
    missing_count = 0.0
    language_score = 0.0

    expected_src = set(example.expected_sources)
    pred_src = set(pred.sources or [])
    correct_count = 0.0
    incorrect_count = 0.0
    for src in pred_src:
        if expected_src.__contains__(src):
            correct_count += 1.0
            expected_src.remove(src)
        else:
            incorrect_count += 1.0
    if len(expected_src) == 0 and len(pred_src) == 0:
        source_score = 1.0
    else:
        missing_count = len(expected_src)
        source_score = correct_count / max((missing_count + incorrect_count + correct_count), 1)

    points = example.expected_answer_points
    graded = judge(
        question=example.question,
        predicted_answer=pred.answer,
        expected_points = points
    )
    point_score = min(max(int(graded.covered_points_count), 0), len(points)) / len(points)
    language_score = 1.0 if graded.detected_language == example.language else 0.0

    pred.answer_language = graded.detected_language
    pred.language_score = language_score
    pred.point_score = point_score
    pred.correct_count = correct_count
    pred.incorrect_count = incorrect_count
    pred.missing_count = missing_count
    pred.source_score = source_score
    pred.answerable_score = answerable_score
    return (0.3 * source_score + 0.7 * point_score) * language_score * answerable_score
