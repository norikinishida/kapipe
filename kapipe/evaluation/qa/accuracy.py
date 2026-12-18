from typing import Any

from ... import utils
from ...datatypes import AnswerItem, QuestionWithAnswer


def accuracy(
    pred_path: str | list[QuestionWithAnswer],
    gold_path: str | list[QuestionWithAnswer],
    exact_match: bool = False
) -> dict[str, Any]:
    scores: dict[str, Any] = {}

    # Load
    if isinstance(pred_path, str):
        pred_answers: list[QuestionWithAnswer] = utils.read_json(pred_path)
    else:
        pred_answers = pred_path
    assert isinstance(pred_answers, list)

    if isinstance(gold_path, str):
        gold_answers: list[QuestionWithAnswer] = utils.read_json(gold_path)
    else:
        gold_answers = gold_path
    assert isinstance(gold_answers, list)

    # Check
    assert len(pred_answers) == len(gold_answers)
    for pred_answer, gold_answer in zip(pred_answers, gold_answers):
        assert pred_answer["question_key"] == gold_answer["question_key"]

    # Evaluate
    scores["accuracy"] = _accuracy(
        pred_answers=pred_answers,
        gold_answers=gold_answers,
        exact_match=exact_match
    )
    return scores

    
def _accuracy(
    pred_answers: list[QuestionWithAnswer],
    gold_answers: list[QuestionWithAnswer],
    exact_match: bool
) -> dict[str, int | float]:
    scores: dict[str, int | float] = {}

    # Initialize accumulators
    total_count: int | float = 0
    total_count_correct: int | float = 0

    for pred_answer, gold_answer in zip(pred_answers, gold_answers):
        # Normalize the predicted answer
        pred_answer_str: str = pred_answer["output_answer"].lower()

        # Count one question (= one gold answer)
        total_count += 1

        # Match against each gold-answer synonym
        gold_answer_items: list[AnswerItem] = gold_answer["answers"]
        for gold_answer_item in gold_answer_items:

            # Normalize the gold-answer synonym
            gold_answer_str: str = gold_answer_item["answer"].lower()

            # Compute an exact-match/paratial-match score
            if exact_match:
                if pred_answer_str == gold_answer_str:
                    total_count_correct += 1
                    break
            else:
                if pred_answer_str in gold_answer_str or gold_answer_str in pred_answer_str:
                    total_count_correct += 1
                    break
        
    scores["total_count"] = total_count
    scores["total_count_correct"] = total_count_correct

    total_count = float(total_count)
    total_count_correct = float(total_count_correct)
    scores["accuracy"] = (
        total_count_correct / total_count
        if total_count != 0 else 0.0
    ) * 100.0

    return scores