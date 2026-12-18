import re
from collections import Counter
from typing import Any

from ... import utils
from ...datatypes import AnswerItem, QuestionWithAnswer


def token_level_f1(
    pred_path: str | list[QuestionWithAnswer],
    gold_path: str | list[QuestionWithAnswer]
) -> dict[str, Any]:
    scores: dict[str, Any] = {}

    # Load
    if isinstance(pred_path, str):
        pred_answers: list[QuestionWithAnswer] = utils.read_json(pred_path)
    else:
        pred_answers = pred_path
    assert isinstance(pred_answers, list)

    # Load gold answers
    if isinstance(gold_path, str):
        gold_answers: list[QuestionWithAnswer] = utils.read_json(gold_path)
    else:
        gold_answers = gold_path
    assert isinstance(gold_answers, list)

    # Check
    assert len(pred_answers) == len(gold_answers)
    for pred_answer, gold_answer in zip(pred_answers, gold_answers):
        assert pred_answer["question_key"] == gold_answer["question_key"]

    # Evaluate predictions
    scores["token_level_f1"] = _token_level_f1(
        pred_answers=pred_answers,
        gold_answers=gold_answers,
    )

    return scores


def _token_level_f1(
    pred_answers: list[QuestionWithAnswer],
    gold_answers: list[QuestionWithAnswer]
) -> dict[str, int | float]:
    scores: dict[str, int | float] = {}

    # Initialize accumulators
    total_count: int | float = 0
    total_score: float = 0.0

    for pred_answer, gold_answer in zip(pred_answers, gold_answers):
        # Normalize the predicted answer in the same style as accuracy.py
        pred_answer_str: str = pred_answer["output_answer"].lower()

        # Count one question (= one gold answer)
        total_count += 1

        # Find the best score over acceptable gold-answer synonyms
        best_score: float = 0.0
        gold_answer_items: list[AnswerItem] = gold_answer["answers"]
        for gold_answer_item in gold_answer_items:
            # Normalize the gold-answer synonym
            gold_answer_str: str = gold_answer_item["answer"].lower()

            # Compute a token-level F1 score
            score: float = _compute_token_level_f1(
                pred_answer_str=pred_answer_str,
                gold_answer_str=gold_answer_str
            )

            # Keep the best synonym score
            best_score = max(best_score, score)

        # Accumulate the best score
        total_score += best_score

    scores["total_count"] = total_count
    scores["total_score"] = total_score

    total_count = float(total_count)
    scores["f1"] = (
        total_score / total_count
        if total_count != 0 else 0.0
    ) * 100.0

    return scores


def _compute_token_level_f1(
    pred_answer_str: str,
    gold_answer_str: str
) -> float:
    # Split answers into simple word tokens
    pred_tokens: list[str] = _tokenize_answer(pred_answer_str)
    gold_tokens: list[str] = _tokenize_answer(gold_answer_str)

    # Handle empty answers
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 1.0 if pred_tokens == gold_tokens else 0.0

    # Count shared tokens
    common: Counter[str] = Counter(pred_tokens) & Counter(gold_tokens)
    num_same: int = sum(common.values())

    # Return zero when there is no token overlap
    if num_same == 0:
        return 0.0

    # Compute precision
    precision: float = num_same / float(len(pred_tokens))

    # Compute recall
    recall: float = num_same / float(len(gold_tokens))

    # Compute F1
    return 2.0 * precision * recall / (precision + recall)


def _tokenize_answer(answer: str) -> list[str]:
    # Remove punctuation-like characters by keeping word tokens
    tokens: list[str] = re.findall(r"\w+", answer)

    # Remove English articles used by SQuAD-style normalization
    # tokens = [
    #     token
    #     for token in tokens
    #     if token not in ["a", "an", "the"]
    # ]

    return tokens