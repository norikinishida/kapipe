from typing import Any

from ... import utils
from ...datatypes import PassagesForOneExample


def mean_average_precision(
    pred_path: str | list[PassagesForOneExample],
    gold_path: str | list[PassagesForOneExample]
) -> dict[str, Any]:
    scores: dict[str, Any] = {}

    # Load
    if isinstance(pred_path, str):
        pred_passages_for_questions: list[PassagesForOneExample] = utils.read_json(pred_path)
    else:
        pred_passages_for_questions = pred_path
    assert isinstance(pred_passages_for_questions, list)

    if isinstance(gold_path, str):
        gold_passages_for_questions: list[PassagesForOneExample] = utils.read_json(gold_path)
    else:
        gold_passages_for_questions = gold_path
    assert isinstance(gold_passages_for_questions, list)

    # Check
    assert len(pred_passages_for_questions) == len(gold_passages_for_questions)
    for pred_passages_for_question, gold_passages_for_question in zip(
        pred_passages_for_questions, gold_passages_for_questions
    ):
        assert pred_passages_for_question["question_key"] == gold_passages_for_question["question_key"]

    # Evaluate
    scores["mean_average_precision"] = _mean_average_precision(
        pred_passages_for_questions=pred_passages_for_questions,
        gold_passages_for_questions=gold_passages_for_questions
    )
    return scores


def _mean_average_precision(
    pred_passages_for_questions: list[PassagesForOneExample],
    gold_passages_for_questions: list[PassagesForOneExample]
) -> dict[str, float]:
    scores: dict[str, float] = {}

    average_precision_list: list[float] = []

    for pred_passages_for_question, gold_passages_for_question in zip(
        pred_passages_for_questions, gold_passages_for_questions
    ):
        # Extract predicted passage keys for the current document
        pred_passage_keys: list[str] = [
            p["passage_key"]
            for p in pred_passages_for_question["passages"]
        ]

        # Remove duplicate predicted passage keys while preserving order
        unique_pred_passage_keys: list[str] = []
        seen_pred_passage_keys: set[str] = set()
        for pred_passage_key in pred_passage_keys:
            if pred_passage_key in seen_pred_passage_keys:
                continue
            unique_pred_passage_keys.append(pred_passage_key)
            seen_pred_passage_keys.add(pred_passage_key)
        pred_passage_keys = unique_pred_passage_keys

        # Extract gold passage keys for the current document
        # and convert to a set for fast lookup.
        gold_passage_keys: list[str] | set[str] = [
            p["passage_key"]
            for p in gold_passages_for_question["passages"]
        ]
        gold_passage_keys = set(gold_passage_keys)

        # Compute average precision for the current document
        hits: int = 0
        sum_precisions: float = 0.0
        for rank, pid in enumerate(pred_passage_keys, 1):
            if pid in gold_passage_keys:
                hits += 1
                sum_precisions += hits / rank
        ap: float = sum_precisions / len(gold_passage_keys)
        average_precision_list.append(ap)

    # Compute mean average precision across all documents
    sum_: float = sum(average_precision_list)
    n: int = len(average_precision_list)
    scores["mean_average_precision"] = (sum_ / n if n != 0 else 0.0) * 100.0

    return scores
