import argparse
import json
import logging
import os
from typing import Any

from tqdm import tqdm

from kapipe import utils
from kapipe.passage_retrieval import Contriever


logger = logging.getLogger(__name__)


EXPECTED_TEST_QUESTION_COUNT = 1_120
TOP_K = 10
MODEL_NAME = "facebook/contriever-msmarco"
MAX_PASSAGE_LENGTH = 512
POOLING_METHOD = "average"
NORMALIZE = False
METRIC = "inner-product"
INDEXING_BATCH_SIZE = 1024
SEARCH_BATCH_SIZE = 10


def main(args: argparse.Namespace) -> None:
    input_questions_file: str = args.input_questions_file
    input_gold_passages_file: str = args.input_gold_passages_file
    input_articles_file: str = args.input_articles_file
    index_dir: str = args.index_dir
    output_articles_file: str = args.output_articles_file

    # Load every filtered test question without applying subsampling
    logger.info("Loading filtered test questions from %s", input_questions_file)
    questions = utils.read_json(input_questions_file)
    if len(questions) != EXPECTED_TEST_QUESTION_COUNT:
        raise ValueError(
            "Expected "
            f"{EXPECTED_TEST_QUESTION_COUNT} filtered test questions, "
            f"but found {len(questions)}"
        )

    logger.info("Loaded %d filtered test questions", len(questions))

    # Load the complete test gold passages and index them by question key
    gold_passages_for_questions = utils.read_json(input_gold_passages_file)
    question_key_to_gold_passages = {
        passages_for_question["question_key"]: (
            passages_for_question["passages"]
        )
        for passages_for_question in gold_passages_for_questions
    }
    if len(question_key_to_gold_passages) != len(gold_passages_for_questions):
        raise ValueError("Found duplicate question keys in gold passages")

    # Instantiate Contriever
    logger.info("Loading Contriever model: %s", MODEL_NAME)
    retriever = Contriever(
        model_name=MODEL_NAME,
        max_passage_length=MAX_PASSAGE_LENGTH,
        pooling_method=POOLING_METHOD,
        normalize=NORMALIZE,
        metric=METRIC,
    )

    # Load the complete corpus with byte-level progress reporting
    input_articles_size = os.path.getsize(input_articles_file)
    logger.info(
        "Loading complete article corpus from %s (%d bytes)",
        input_articles_file,
        input_articles_size,
    )
    articles: list[dict[str, Any]] = []
    with open(input_articles_file, "rb") as file:
        with tqdm(
            total=input_articles_size,
            desc="Loading StreamingQA articles",
            unit="B",
            unit_scale=True,
            mininterval=1.0,
        ) as progress:
            for line in file:
                progress.update(len(line))
                if line.strip():
                    articles.append(json.loads(line))
    logger.info("Loaded %d article records", len(articles))

    # Build and save the complete Contriever index
    logger.info(
        "Building Contriever index in %s with batch size %d",
        index_dir,
        INDEXING_BATCH_SIZE,
    )
    retriever.make_index(
        passages=articles,
        index_dir=index_dir,
        batch_size=INDEXING_BATCH_SIZE,
    )
    logger.info("Completed Contriever indexing")

    # Collect every official gold article before adding retrieval results
    selected_passage_keys: set[str] = set()
    for question in questions:
        gold_passages = question_key_to_gold_passages[question["question_key"]]
        if len(gold_passages) != 1:
            raise ValueError(
                "Expected one gold passage for "
                f"{question['question_key']}, but found {len(gold_passages)}"
            )
        selected_passage_keys.add(gold_passages[0]["passage_key"])
    gold_article_count = len(selected_passage_keys)
    logger.info("Collected %d unique gold passage keys", gold_article_count)

    # Retrieve the top-10 articles for every filtered test question
    logger.info(
        "Retrieving top-%d articles for %d questions",
        TOP_K,
        len(questions),
    )
    for start_i in tqdm(
        range(0, len(questions), SEARCH_BATCH_SIZE),
        desc="Retrieving StreamingQA test articles",
    ):
        batch_questions = questions[start_i:start_i + SEARCH_BATCH_SIZE]
        batch_passages = retriever.search(
            queries=[question["question"] for question in batch_questions],
            top_k=TOP_K,
        )
        for passages in batch_passages:
            if len(passages) != TOP_K:
                raise ValueError(
                    f"Expected {TOP_K} retrieved articles, "
                    f"but found {len(passages)}"
                )
            selected_passage_keys.update(
                passage["passage_key"]
                for passage in passages
            )

    logger.info(
        "Collected %d unique gold and retrieved passage keys",
        len(selected_passage_keys),
    )

    # Read only the selected article records and remove repeated passage keys
    selected_articles: dict[str, dict[str, Any]] = {}
    logger.info(
        "Scanning %s to resolve %d selected passage keys",
        input_articles_file,
        len(selected_passage_keys),
    )
    with open(input_articles_file, "rb") as file:
        with tqdm(
            total=input_articles_size,
            desc="Collecting selected StreamingQA articles",
            unit="B",
            unit_scale=True,
            mininterval=1.0,
        ) as progress:
            for line in file:
                progress.update(len(line))
                if not line.strip():
                    continue
                article = json.loads(line)
                passage_key = article["passage_key"]
                if (
                    passage_key in selected_passage_keys
                    and passage_key not in selected_articles
                ):
                    selected_articles[passage_key] = article
    logger.info(
        "Resolved %d unique selected articles",
        len(selected_articles),
    )

    # Validate that all selected passage keys have corresponding articles
    missing_passage_keys = selected_passage_keys - set(selected_articles)
    if missing_passage_keys:
        examples = sorted(missing_passage_keys)[:10]
        raise ValueError(f"Missing selected StreamingQA articles: {examples}")

    # Write exactly one record per article in passage-key order
    logger.info(
        "Writing %d articles in passage-key order to %s",
        len(selected_articles),
        output_articles_file,
    )
    output_dir = os.path.dirname(output_articles_file)
    if output_dir:
        utils.mkdir(output_dir)
    with open(output_articles_file, "w", encoding="utf-8") as file:
        for passage_key in sorted(selected_articles):
            article = selected_articles[passage_key]
            file.write(json.dumps(article, ensure_ascii=False) + "\n")

    logger.info("Gold articles: %d", gold_article_count)
    logger.info(
        "Gold and retrieved articles: %d",
        len(selected_articles),
    )
    logger.info(
        "Saved filtered test articles to %s",
        output_articles_file,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_questions_file",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--input_gold_passages_file",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--input_articles_file",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--index_dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output_articles_file",
        type=str,
        required=True,
    )
    args = parser.parse_args()
    main(args)
