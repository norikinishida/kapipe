import argparse
import os
from typing import Any

from datasets import IterableDataset, load_dataset
from tqdm import tqdm

from kapipe import utils


def main(args: argparse.Namespace) -> None:
    output_dir: str = args.output_dir

    # Create the output directory
    utils.mkdir(output_dir)

    # Convert the official training and validation splits
    split_mapping = {
        "train": "train",
        "validation": "dev",
    }

    # Process each split and save the results to the output directory
    for source_split, output_split in split_mapping.items():
        process_split(
            source_split=source_split,
            output_split=output_split,
            output_dir=output_dir,
        )


def process_split(
    source_split: str,
    output_split: str,
    output_dir: str,
) -> None:
    # Stream the HotpotQA-compatible 2WikiMultiHopQA data from Hugging Face
    dataset = load_dataset(
        "framolfese/2WikiMultihopQA",
        split=source_split,
        streaming=True,
    )
    assert isinstance(dataset, IterableDataset)

    questions: list[dict[str, Any]] = []
    gold_passages_for_questions: list[dict[str, Any]] = []
    sentence_level_gold_passages_for_questions: list[dict[str, Any]] = []
    gold_passages_with_distractors_for_questions: list[dict[str, Any]] = []

    # Convert every QA instance and its context annotations
    for data in tqdm(dataset, desc=f"Processing {source_split}"):
        # Validate the primary QA fields
        assert isinstance(data["id"], str)
        assert isinstance(data["question"], str)
        assert isinstance(data["answer"], str)
        assert isinstance(data["type"], str)

        # Preserve the structured reasoning evidence supplied by 2WikiMultiHopQA
        evidences: list[list[str]] = data["evidences"]
        assert isinstance(evidences, list)
        assert all(isinstance(evidence, list) for evidence in evidences)
        assert all(
            all(isinstance(value, str) for value in evidence)
            for evidence in evidences
        )

        question_key = f"2wikimultihopqa/{output_split}/{data['id']}"

        question = {
            "question_key": question_key,
            "question": data["question"],
            "answers": [
                {
                    "answer": data["answer"],
                }
            ],
            "type": data["type"],
            "evidences": evidences,
        }
        questions.append(question)

        # Validate the provided paragraph fields
        original_contexts = data["context"]
        assert isinstance(original_contexts, dict)

        context_titles: list[str] = original_contexts["title"]
        context_sentence_lists: list[list[str]] = original_contexts["sentences"]

        assert isinstance(context_titles, list)
        assert isinstance(context_sentence_lists, list)
        assert len(context_titles) == len(context_sentence_lists)

        # Convert all provided paragraphs into the common passage format
        all_passages: list[dict[str, str]] = []
        sentences_by_title: dict[str, list[str]] = {}
        passage_key_by_title: dict[str, str] = {}

        for paragraph_index, (title, sentences) in enumerate(
            zip(context_titles, context_sentence_lists, strict=True)
        ):
            assert isinstance(title, str)
            assert isinstance(sentences, list)
            assert all(isinstance(sentence, str) for sentence in sentences)
            # Remove exact duplicate paragraphs present in the released data
            if title in sentences_by_title:
                assert sentences_by_title[title] == sentences
                continue

            sentences_by_title[title] = sentences
            passage_key = f"{question_key}/paragraph#{paragraph_index:04d}"
            passage_key_by_title[title] = passage_key

            passage = {
                "passage_key": passage_key,
                "title": title,
                "text": " ".join(sentence.strip() for sentence in sentences).strip(),
            }
            all_passages.append(passage)

        # Validate the sentence-level supporting-fact annotations
        original_supporting_facts = data["supporting_facts"]
        assert isinstance(original_supporting_facts, dict)

        supporting_titles: list[str] = original_supporting_facts["title"]
        supporting_sentence_indices: list[int] = original_supporting_facts["sent_id"]
        assert isinstance(supporting_titles, list)
        assert isinstance(supporting_sentence_indices, list)
        assert len(supporting_titles) == len(supporting_sentence_indices)

        # Resolve supporting facts against the provided paragraphs
        sentence_level_passages: list[dict[str, str]] = []

        for title, sentence_index in zip(
            supporting_titles,
            supporting_sentence_indices,
            strict=True,
        ):
            assert isinstance(title, str)
            assert isinstance(sentence_index, int)
            assert title in sentences_by_title
            # assert 0 <= sentence_index < len(sentences_by_title[title])
            # Skip malformed supporting-fact annotations
            if not 0 <= sentence_index < len(sentences_by_title[title]):
                print(
                    "Skipping an invalid supporting fact: "
                    f"id={data['id']}, "
                    f"title={title}, "
                    f"sent_id={sentence_index}, "
                    f"sentence_count={len(sentences_by_title[title])}"
                )
                continue

            sentence_level_passage = {
                "passage_key": (
                    f"{passage_key_by_title[title]}"
                    f"/sentence#{sentence_index:04d}"
                ),
                "title": title,
                "text": sentences_by_title[title][sentence_index].strip(),
            }
            sentence_level_passages.append(sentence_level_passage)

        # Select complete paragraphs containing supporting facts
        supporting_title_set = set(supporting_titles)
        gold_passages = [
            passage
            for passage in all_passages
            if passage["title"] in supporting_title_set
        ]

        # Verify that every supporting title has a corresponding paragraph
        assert {
            passage["title"]
            for passage in gold_passages
        } == supporting_title_set

        gold_passages_for_questions.append(
            {
                "question_key": question_key,
                "passages": gold_passages,
            }
        )
        sentence_level_gold_passages_for_questions.append(
            {
                "question_key": question_key,
                "passages": sentence_level_passages,
            }
        )
        gold_passages_with_distractors_for_questions.append(
            {
                "question_key": question_key,
                "passages": all_passages,
            }
        )

    # Define the four output files
    output_file_path = os.path.join(output_dir, f"{output_split}.json")
    gold_passages_output_file_path = os.path.join(
        output_dir,
        f"{output_split}.gold_passages.json",
    )
    sentence_level_gold_passages_output_file_path = os.path.join(
        output_dir,
        f"{output_split}.gold_passages_at_sentence_level.json",
    )
    gold_passages_with_distractors_output_file_path = os.path.join(
        output_dir,
        f"{output_split}.gold_passages_with_distractors.json",
    )

    # Save the QA instances and the three passage variants
    utils.write_json(
        output_file_path,
        questions,
        ensure_ascii=False,
    )
    utils.write_json(
        gold_passages_output_file_path,
        gold_passages_for_questions,
        ensure_ascii=False,
    )
    utils.write_json(
        sentence_level_gold_passages_output_file_path,
        sentence_level_gold_passages_for_questions,
        ensure_ascii=False,
    )
    utils.write_json(
        gold_passages_with_distractors_output_file_path,
        gold_passages_with_distractors_for_questions,
        ensure_ascii=False,
    )

    print(f"Processed and saved {len(questions)} questions into {output_file_path}")
    print(
        f"Processed and saved {len(gold_passages_for_questions)} gold passage records "
        f"into {gold_passages_output_file_path}"
    )
    print(
        f"Processed and saved {len(sentence_level_gold_passages_for_questions)} "
        "sentence-level gold passage records into "
        f"{sentence_level_gold_passages_output_file_path}"
    )
    print(
        f"Processed and saved {len(gold_passages_with_distractors_for_questions)} "
        "gold passage records with distractors into "
        f"{gold_passages_with_distractors_output_file_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )
    args = parser.parse_args()
    main(args)
