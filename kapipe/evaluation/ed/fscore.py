from typing import Any

from ... import utils
from ...datatypes import Document, Mention


def fscore(
    pred_path: str | list[Document],
    gold_path: str | list[Document],
    inkb: bool = True,
    skip_normalization: bool = False,
    on_predicted_spans: bool = False
) -> dict[str, Any]:
    if on_predicted_spans:
        # We do not compute normalized accuracy for predicted spans
        assert skip_normalization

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

    # Evaluate
    key1: str = "inkb_fscore" if inkb else "fscore"
    key2: str = "inkb_normalized_fscore" if inkb else "normalized_fscore"
    scores[key1] = _fscore(
        pred_documents=pred_documents,
        gold_documents=gold_documents,
        inkb=inkb,
        normalized=False,
        on_predicted_spans=on_predicted_spans
    )
    if not skip_normalization:
        scores[key2] = _fscore(
            pred_documents=pred_documents,
            gold_documents=gold_documents,
            inkb=inkb,
            normalized=True,
            on_predicted_spans=on_predicted_spans
        )
    return scores

def _fscore(
    pred_documents: list[Document],
    gold_documents: list[Document],
    inkb: bool,
    normalized: bool,
    on_predicted_spans: bool
) -> dict[str, int | float]:
    scores: dict[str, int | float] = {}

    total_count_mentions: int | float = 0
    total_count_mentions_with_candidates: int | float = 0
    total_count_correct: int | float = 0
    for pred_doc, gold_doc in zip(pred_documents, gold_documents):
        pred_mentions: list[Mention] | set[tuple[tuple[int, int], str]] = pred_doc["mentions"]
        gold_mentions: list[Mention] | set[tuple[tuple[int, int], str]] = gold_doc["mentions"]
        if not on_predicted_spans:
            assert len(pred_mentions) == len(gold_mentions)
        # For InKB mode, skip mentions without valid KB entities
        if inkb:
            # NOTE: Order should be: pred -> gold
            if not on_predicted_spans:
                pred_mentions = [
                    y for y_i, y in enumerate(pred_mentions)
                    if gold_mentions[y_i]["in_kb"]
                ]
            gold_mentions = [
                y for y_i, y in enumerate(gold_mentions)
                if gold_mentions[y_i]["in_kb"]
            ]
        # For normalized mode,
        #   skip mentions without gold entities in the candidates.
        if normalized:
            # NOTE: Order should be: pred -> gold
            pred_mentions = [
                y for y_i, y in enumerate(pred_mentions)
                if gold_mentions[y_i]["in_cand"]
            ]
            gold_mentions = [
                y for y_i, y in enumerate(gold_mentions)
                if gold_mentions[y_i]["in_cand"]
            ]
        pred_mentions = set([
            (tuple(y["span"]), y["entity_id"]) for y in pred_mentions
            if y["entity_id"] != "NO-PRED"
        ])
        gold_mentions = set([
            (tuple(y["span"]), y["entity_id"]) for y in gold_mentions
        ])
        total_count_mentions += len(gold_mentions)
        total_count_mentions_with_candidates += len(pred_mentions)
        total_count_correct += len(pred_mentions & gold_mentions)
    scores["total_count_mentions"] = total_count_mentions
    scores["total_count_mentions_with_candidates"] \
        = total_count_mentions_with_candidates
    scores["total_count_correct"] = total_count_correct

    total_count_mentions = float(total_count_mentions)
    total_count_mentions_with_candidates = float(total_count_mentions_with_candidates)
    total_count_correct = float(total_count_correct)
    precision: float = (
        total_count_correct / total_count_mentions_with_candidates
        if total_count_mentions_with_candidates != 0 else 0.0
    )
    recall: float = (
        total_count_correct / total_count_mentions
        if total_count_mentions != 0 else 0.0
    )
    if precision + recall == 0:
        f1: float = 0.0
    else:
        f1 = 2.0 * (precision * recall) / (precision + recall)
    scores["precision"] = precision * 100.0
    scores["recall"] = recall * 100.0
    scores["f1"] = f1 * 100.0

    return scores

