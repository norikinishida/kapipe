from typing import Any

from ... import utils
from ...datatypes import Document, Entity


def entity_level_fscore(
    pred_path: str | list[Document],
    gold_path: str | list[Document],
    ignored_types: list[str] | None = None,
    ignored_ids: list[str] | None = None
) -> dict[str, Any]:
    scores: dict[str, Any] = {}

    # Load
    if isinstance(pred_path, str):
        pred_documents: list[Document] = utils.read_json(pred_path)
    else:
        pred_documents = pred_path
    assert isinstance(pred_documents, list)
    if isinstance(gold_path, str):
        gold_documents: list[Document] = utils.read_json(gold_path)
    else:
        gold_documents = gold_path
    assert isinstance(gold_documents, list)
 
    # Check
    assert len(pred_documents) == len(gold_documents)
    for pred_doc, gold_doc in zip(pred_documents, gold_documents):
        assert pred_doc["doc_key"] == gold_doc["doc_key"]

    if ignored_types is None:
        ignored_types = []
    if ignored_ids is None:
        ignored_ids = []

    # Evaluate
    scores["entity_level_fscore"] = _entity_level_fscore(
        pred_documents=pred_documents,
        gold_documents=gold_documents,
        ignored_types=ignored_types,
        ignored_ids=ignored_ids
    )
    return scores


def _entity_level_fscore(
    pred_documents: list[Document],
    gold_documents: list[Document],
    ignored_types: list[str],
    ignored_ids: list[str]
) -> dict[str, int | float]:
    scores: dict[str, int | float] = {}

    total_count_gold_entities: int | float = 0
    total_count_pred_entities: int | float = 0
    total_count_correct: int | float = 0
    for pred_doc, gold_doc in zip(pred_documents, gold_documents):
        pred_entities: list[Entity] | set[str] = pred_doc["entities"]
        gold_entities: list[Entity] | set[str] = gold_doc["entities"]
        pred_entities = set([
            y["entity_id"] for y in pred_entities
            if (
                y["entity_id"] != "NO-PRED"
                and
                (not y["entity_type"] in ignored_types)
            )
        ])
        gold_entities = set([
            y["entity_id"] for y in gold_entities
            if (
                not(any([y["entity_id"].startswith(x) for x in ignored_ids]))
                and
                (not y["entity_type"] in ignored_types)
            )
        ])
        total_count_pred_entities += len(pred_entities)
        total_count_gold_entities += len(gold_entities)
        total_count_correct += len(pred_entities & gold_entities)
    scores["total_count_pred_entities"] = total_count_pred_entities
    scores["total_count_gold_entities"] = total_count_gold_entities
    scores["total_count_correct"] = total_count_correct

    total_count_pred_entities = float(total_count_pred_entities)
    total_count_gold_entities = float(total_count_gold_entities)
    total_count_correct = float(total_count_correct)
    precision: float = (
        total_count_correct / total_count_pred_entities
        if total_count_pred_entities != 0 else 0.0
    )
    recall: float = (
        total_count_correct / total_count_gold_entities
        if total_count_gold_entities != 0 else 0.0
    )
    if precision + recall == 0:
        f1: float = 0.0
    else:
        f1 = 2.0 * (precision * recall) / (precision + recall)
    scores["precision"] = precision * 100.0
    scores["recall"] = recall * 100.0
    scores["f1"] = f1 * 100.0

    return scores
