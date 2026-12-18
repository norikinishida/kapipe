from typing import Any

from ... import utils
from ...datatypes import AnswerItem, QuestionWithAnswer


def recall(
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
    scores["recall"] = _recall(
        pred_answers=pred_answers,
        gold_answers=gold_answers,
        exact_match=exact_match
    )
    return scores

    
def _recall(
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

        # Collect synonyms for each gold answer
        index_to_synonyms: dict[int, list[str]] = {}
        gold_answer_items: list[AnswerItem] = gold_answer["answers"]
        for gold_answer_item in gold_answer_items:
            if gold_answer_item["answer_type"] == "list":
                # Normalize the gold-answer synonym
                gold_answer_str: str = gold_answer_item["answer"].lower()

                # Initialize the list of synonyms for this gold answer
                list_index: int = gold_answer_item["list_index"]
                if list_index not in index_to_synonyms:
                    index_to_synonyms[list_index] = []

                # Append the normalized synonym to the list
                index_to_synonyms[list_index].append(gold_answer_str)

        for list_index, synonyms in index_to_synonyms.items():
            # Count one gold answer
            total_count += 1

            # Match against each gold-answer synonym
            for gold_answer_str in synonyms:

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
    scores["recall"] = (
        total_count_correct / total_count
        if total_count != 0 else 0.0
    ) * 100.0

    return scores