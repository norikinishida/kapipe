from __future__ import annotations

from collections.abc import Iterator
import copy
import json
import logging
import os
import re
from typing import Any
import unicodedata

import torch
from tqdm import tqdm

from .. import evaluation
from .. import utils
from ..datatypes import (
    Document,
    Mention,
)
from ..llms import HuggingFaceLLM, OpenAILLM
from ..resources import resolve_snapshot_path
from .base import BaseNER


logger: logging.Logger = logging.getLogger(__name__)


class LLMNER(BaseNER):

    @classmethod
    def from_identifier(
        cls,
        model: HuggingFaceLLM | OpenAILLM,
        identifier: str,
    ) -> "LLMNER":

        # Resolve the public identifier to the corresponding local snapshot
        snapshot_path: str = resolve_snapshot_path(
            component_name="ner",
            method_name="llm_ner",
            identifier=identifier,
        )

        # Load the extractor from the resolved snapshot
        extractor: LLMNER = cls.from_snapshot(
            model=model,
            snapshot_path=snapshot_path,
        )

        # Store the public identifier for later inspection
        extractor.identifier: str = identifier

        return extractor

    @classmethod
    def from_snapshot(
        cls,
        model: HuggingFaceLLM | OpenAILLM,
        snapshot_path: str,
    ) -> "LLMNER":

        # Define the default paths for the resources in the snapshot
        component_config_path: str = snapshot_path + "/component_config.json"
        vocab_path: str = snapshot_path + "/entity_types.vocab.txt"
        meta_info_path: str = snapshot_path + "/etype_meta_info.json"
        demonstration_documents_path: str | None = (
            snapshot_path + "/demonstration_documents.json"
        )

        # Set the demonstration documents to None if the file does not exist
        if not os.path.exists(demonstration_documents_path):
            demonstration_documents_path = None

        # Load the component configuration
        component_config: dict[str, Any] = utils.read_json(component_config_path)
        logger.info(f"Loaded component configuration from {component_config_path}")
        logger.info(utils.pretty_format_dict(component_config))

        # Initialize the extractor from explicit snapshot resources
        extractor: LLMNER = cls(
            # External
            model=model,
            # Internal
            **component_config,
            vocab_etype=vocab_path,
            etype_meta_info=meta_info_path,
            # Optional (Internal)
            demonstration_documents=demonstration_documents_path,
        )

        # Store the snapshot path for later inspection
        extractor.snapshot_path: str = snapshot_path

        return extractor

    def __init__(
        self,
        # External
        model: HuggingFaceLLM | OpenAILLM,
        # Internal
        vocab_etype: dict[str, int] | str,
        etype_meta_info: dict[str, dict[str, str]] | str,
        prompt_template_name_or_path: str = "ner_15_zeroshot",
        # Optional (Internal)
        demonstration_documents: list[Document] | str | None = None,
        # Optional
        **unused_kwargs: object,
    ) -> None:
        logger.info("########## LLMNER Initialization Starts ##########")

        self.model: HuggingFaceLLM | OpenAILLM = model
        self.prompt_template_name_or_path: str = prompt_template_name_or_path

        # Load the entity-type vocabulary
        if isinstance(vocab_etype, str):
            vocab_path: str = vocab_etype
            vocab_etype = utils.read_vocab(vocab_path)
            logger.info(f"Loaded entity type vocabulary from {vocab_path}")
        self.vocab_etype: dict[str, int] = vocab_etype
        self.ivocab_etype: dict[int, str] = {
            entity_type_id: entity_type
            for entity_type, entity_type_id in self.vocab_etype.items()
        }

        # Load human-readable entity-type names and definitions. These values
        # are inserted into prompts and used to normalize generated labels.
        if isinstance(etype_meta_info, str):
            meta_path: str = etype_meta_info
            etype_meta_info = utils.read_json(meta_path)
            logger.info(f"Loaded entity type meta-information from {meta_path}")
        self.etype_meta_info: dict[str, dict[str, str]] = etype_meta_info

        # Load the demonstration documents
        if isinstance(demonstration_documents, str):
            demonstration_documents_path: str = demonstration_documents
            demonstration_documents = utils.read_json(demonstration_documents_path)
            logger.info(
                f"Loaded {len(demonstration_documents)} demonstration documents "
                f"from {demonstration_documents_path}"
            )
        elif demonstration_documents is None:
            # Use an empty list for zero-shot setting
            demonstration_documents = []
        self.demonstration_documents: list[Document] = demonstration_documents

        # Load the prompt template
        self.prompt_template: str = utils.read_prompt_template(
            prompt_template_name_or_path=self.prompt_template_name_or_path,
            prompt_template_package_name="kapipe.ner.prompt_templates",
        )

        # Validate the prompt template
        if "{entity_types_prompt}" not in self.prompt_template:
            raise ValueError(
                "The prompt template must contain {entity_types_prompt}."
            )
        if "{test_case_prompt}" not in self.prompt_template:
            raise ValueError(
                "The prompt template must contain {test_case_prompt}."
            )

        # Generate the prompt section for entity types
        self.entity_types_prompt: str = ""
        for etype in vocab_etype.keys():
            pretty_name: str = self.etype_meta_info[etype]["Pretty Name"]
            definition: str = self.etype_meta_info[etype]["Definition"]
            self.entity_types_prompt += f"- {pretty_name}: {definition}\n"
        self.entity_types_prompt = self.entity_types_prompt.rstrip()

        # Generate the prompt section for demonstrations
        self.demonstrations_prompt: str = self.generate_demonstrations_prompt()

        # Create entity type mapping (normalized pretty name -> canonical name)
        # e.g., "Location" -> "LOC"
        self.normalized_to_canonical: dict[str, str] = {}
        for etype in self.vocab_etype.keys():
            pretty_name = self.etype_meta_info[etype]["Pretty Name"]
            normalized_pretty_name: str = pretty_name.lower()
            self.normalized_to_canonical[normalized_pretty_name] = etype

        logger.info("########## LLMNER Initialization Ends ##########")

    def save(self, snapshot_path: str) -> None:
        """Save the configuration, entity-type vocabulary, meta-information, and demonstration documents to a snapshot."""

        component_config_path: str = snapshot_path + "/component_config.json"
        vocab_path: str = snapshot_path + "/entity_types.vocab.txt"
        meta_info_path: str = snapshot_path + "/etype_meta_info.json"
        demonstration_documents_path: str = snapshot_path + "/demonstration_documents.json"

        component_config: dict[str, Any] = {
            "prompt_template_name_or_path": self.prompt_template_name_or_path,
        }

        utils.write_json(component_config_path, component_config)
        utils.write_vocab(vocab_path, self.vocab_etype, write_frequency=False)
        utils.write_json(meta_info_path, self.etype_meta_info)
        utils.write_json(demonstration_documents_path, self.demonstration_documents)

    def extract(
        self,
        document: Document,
    ) -> Document:
        """Extract named entity mentions from a single document."""

        with torch.no_grad():
            # Switch to inference mode for Hugging Face models
            if self.model.provider == "hf":
                self.model.llm.eval()

            # Generate the prompt
            prompt: str = self.generate_prompt(
                document=document,
            )

            # Generate the response
            generated_text: str = self.model.generate(prompt)

            # Parse the generated text into mentions
            mentions: list[Mention] = self.parse(
                document=document,
                generated_text=generated_text
            )

            # Integrate the mentions into the document
            result_document: Document = copy.deepcopy(document)
            result_document["mentions"] = mentions
            result_document["ner_prompt"] = prompt
            result_document["ner_generated_text"] = generated_text

            return result_document

    def generate_prompt(
        self,
        document: Document,
    ) -> str:
        """Generate the prompt for the input document."""

        # Generate the prompt section for the test case
        test_case_prompt: str = self.generate_test_case_prompt(
            document=document
        )

        # Combine all the prompt sections
        prompt: str = self.prompt_template.format(
            entity_types_prompt=self.entity_types_prompt,
            demonstrations_prompt=self.demonstrations_prompt,
            test_case_prompt=test_case_prompt
        )

        return prompt

    def generate_demonstrations_prompt(self) -> str:
        """Generate the prompt for the demonstrations."""

        prompt: str = ""
        n_demos: int = len(self.demonstration_documents)
        for demo_i, demo_doc in enumerate(self.demonstration_documents):
            # Example ID
            prompt += f"Example {demo_i+1}:\n"

            # Input
            prompt += "Input:\n"
            prompt += f"{self.generate_input_text_prompt(document=demo_doc)}\n"

            # Output
            prompt += "Output:\n"
            prompt += f"{self.generate_output_prompt(document=demo_doc)}\n"

            if demo_i < n_demos - 1:
                prompt += "\n"

        return prompt.rstrip()
        
    def generate_test_case_prompt(self, document: Document) -> str:
        """Generate the prompt for the test case."""

        # Input
        prompt: str = ""
        prompt += "Input:\n"
        prompt += f"{self.generate_input_text_prompt(document=document)}\n"

        return prompt.rstrip()

    def generate_input_text_prompt(self, document: Document) -> str:
        """Generate the prompt for the input text."""

        prompt: str = " ".join(document["sentences"]) + "\n"

        return prompt.rstrip()

    def generate_output_prompt(self, document: Document) -> str:
        """Generate the prompt for the output mentions."""

        # Convert the gold mentions into JSON records
        records: list[dict[str, str]] = []
        words: list[str] = " ".join(document["sentences"]).split()
        for mention in document["mentions"]:
            begin_i: int
            end_i: int
            begin_i, end_i = mention["span"]
            name: str = " ".join(words[begin_i: end_i + 1])
            etype: str = mention["entity_type"]
            if etype in self.etype_meta_info:
                pretty_name: str = self.etype_meta_info[etype]["Pretty Name"]
            else:
                pretty_name = etype
            records.append({
                "mention": name,
                "entity_type": pretty_name
            })

        # Serialize the records as a JSON array
        return json.dumps(records, ensure_ascii=False, indent=4)

    def parse(self, document: Document, generated_text: str) -> list[Mention]:
        """Parse the generated text into the mentions."""

        doc_key: str = document["doc_key"]

        # Get mapping from character position to word position (index)
        original_words: list[str] = " ".join(document["sentences"]).split()
        normalized_words: list[str] = [
            unicodedata.normalize("NFC", w).lower() for w in original_words
        ]
        normalized_text: str = " ".join(normalized_words)
       
        # NOTE: `char_index_to_word_index` must be created based on
        #       the normalized (lowered) text.
        char_index_to_word_index: list[int | None] = []
        for w_i, w in enumerate(normalized_words):
            # n_chars = len(w)
            # char_index_to_word_index.extend([w_i] * n_chars)
            # char_index_to_word_index.append(None) # for space between words
            if w_i > 0:
                char_index_to_word_index.append(None) # space
            for _ in w:
                char_index_to_word_index.append(w_i)

        # Create a mapping from token index to sentence index
        token_index_to_sent_index: list[int] = []
        for s_i, sent in enumerate(document["sentences"]):
            s_len: int = len(sent.split())
            token_index_to_sent_index.extend([s_i] * s_len)

        # Parse the generated response as a JSON array
        records: list[dict[str, Any]] = utils.safe_json_loads(
            generated_text=generated_text,
            fallback=[],
            list_type=True,
        )

        # Parse the generated records and extract mention tuples
        # (begin_token_index, end_token_index, entity_type)
        tuples: list[tuple[int, int, str]] = []
        for record in records:

            # Skip malformed array elements
            if not isinstance(record, dict):
                logger.warning(
                    "[%s] Skipped an entity mention that is not a JSON "
                    "object: %s",
                    doc_key,
                    record,
                )
                continue

            # Skip records that do not contain all required keys
            required_keys: set[str] = {"mention", "entity_type"}
            if not required_keys.issubset(record.keys()):
                logger.warning(
                    "[%s] Skipped an entity mention with missing fields: %s",
                    doc_key,
                    record,
                )
                continue

            # Skip records with a non-string mention
            name: str = record["mention"]
            if not isinstance(name, str):
                logger.warning(
                    "[%s] Skipped an entity mention with a non-string "
                    "mention: %s",
                    doc_key,
                    record,
                )
                continue
            name = name.strip()

            # Skip entries with a non-string entity type
            entity_type: str = record["entity_type"]
            if not isinstance(entity_type, str):
                logger.warning(
                    "[%s] Skipped an entity mention with a non-string "
                    "entity type: %s",
                    doc_key,
                    record,
                )
                continue
            entity_type = entity_type.strip()

            # Check whether the mention can be found in the input text
            # i.e., get word-level spans
            normalized_name: str = name.lower()
            normalized_name = unicodedata.normalize("NFC", normalized_name)
            spans: list[tuple[int, int]] = self.extract_word_level_spans(
                normalized_name=normalized_name,
                normalized_text=normalized_text,
                char_index_to_word_index=char_index_to_word_index
            )

            # Remove cross-sentence spans
            spans = [
                (b,e) for b,e in spans
                if token_index_to_sent_index[b] == token_index_to_sent_index[e]
            ]

            # Remove very long spans
            spans = [(b,e) for b,e in spans if (e - b) <= 10]

            # Skip this record if no mention string is detected
            if len(spans) == 0:
                logger.info(
                    f"[{doc_key}] Skipped a generated entity mention with "
                    f"an invalid mention: '{record}'"
                )
                continue

            # Check whether the entity type can be found in the possible list
            normalized_entity_type: str = entity_type.lower()
            if not normalized_entity_type in self.normalized_to_canonical:
                logger.info(
                    f"[{doc_key}] A generated entity mention contains an "
                    f"invalid entity type: '{record}'"
                )
                # NOTE: Keep entity types that are not in the possible list
                # continue

            # Map the normalized entity type to the canonical entity type
            canonical_entity_type: str = self.normalized_to_canonical.get(
                normalized_entity_type,
                entity_type
            )

            # Add new tuples
            for begin_token_i, end_token_i in spans:
                tuple_: tuple[int, int, str] = (begin_token_i, end_token_i, canonical_entity_type)
                if not tuple_ in tuples:
                    tuples.append(tuple_)

        # Convert the tuples
        mentions: list[Mention] = []
        for (begin_i, end_i, etype) in tuples:
            name = " ".join(original_words[begin_i: end_i + 1])
            mentions.append({
                "span": (begin_i, end_i),
                "name": name,
                "entity_type": etype,
            })
        mentions = sorted(mentions, key=lambda m: m["span"])

        return mentions

    def extract_word_level_spans(
        self,
        normalized_name: str,
        normalized_text: str,
        char_index_to_word_index: list[int | None]
    ) -> list[tuple[int, int]]:
        """Extract word-level spans of a mention string in the input text."""

        spans: list[tuple[int, int]] = []
        pattern: str = r"\s*".join(re.escape(c) for c in normalized_name)
        results: Iterator[re.Match[str]] = re.finditer(
            " " + pattern + " ",
            " " + normalized_text + " "
        )
        for result in results:
            begin_char_i: int
            end_char_i: int
            begin_char_i, end_char_i = result.span()
            begin_char_i += 1 # remove leading space
            end_char_i -= 1 # remove trailing space
            begin_char_i -= 1 # remove initial space added to normalized_text
            end_char_i -= 1
            begin_word_i: int | None = char_index_to_word_index[begin_char_i]
            end_word_i: int | None = char_index_to_word_index[end_char_i - 1]
            spans.append((begin_word_i, end_word_i))

        return spans

    def submit_batch(
        self,
        documents: list[Document],
    ) -> list[str]:
        """Submit NER prompts and return the OpenAI Batch IDs.

        Pass the same documents in the same order to fetch_and_process_batch().
        Keep the model settings and prompt template unchanged between calls.
        """

        # Validate that the model is an OpenAILLM instance for Batch API usage
        if not isinstance(self.model, OpenAILLM):
            raise TypeError("Batch API requires OpenAILLM")

        # Generate prompts using the same method as extract()
        prompts: list[str] = []
        for document in documents:
            prompt: str = self.generate_prompt(document=document)
            prompts.append(prompt)

        # Submit the prompts and get the Batch IDs
        batch_ids: list[str] = self.model.submit_batch(prompts=prompts)
        return batch_ids

    def fetch_and_process_batch(
        self,
        documents: list[Document],
        batch_ids: list[str],
    ) -> list[Document]:
        """Fetch responses and extract mentions from the original documents.

        Require the same documents, order, model settings, and prompt template
        used at submission. Raise an error if the batch is not complete.
        """

        # Validate that the model is an OpenAILLM instance for Batch API usage
        if not isinstance(self.model, OpenAILLM):
            raise TypeError("Batch API requires OpenAILLM")

        # Fetch generated texts in the original request order
        generated_texts: list[str] = self.model.fetch_batch(batch_ids=batch_ids)

        # Validate that the number of generated texts matches the number of documents
        if len(generated_texts) != len(documents):
            raise ValueError("The response count does not match the document count")

        # Process each Batch response using the same procedure as extract()
        result_documents: list[Document] = []
        for document, generated_text in zip(
            documents,
            generated_texts,
            strict=True,
        ):
            # Regenerate the original prompt stored in the result
            prompt: str = self.generate_prompt(document=document)

            # Parse the generated text into mentions
            mentions: list[Mention] = self.parse(
                document=document,
                generated_text=generated_text
            )

            # Integrate the mentions into the document
            result_document: Document = copy.deepcopy(document)
            result_document["mentions"] = mentions
            result_document["ner_prompt"] = prompt
            result_document["ner_generated_text"] = generated_text
            result_documents.append(result_document)

        return result_documents


#####################
# Trainer (Evaluator)
#####################


class LLMNERTrainer:

    def __init__(self, base_output_path: str) -> None:
        self.base_output_path: str = base_output_path
        self.paths: dict[str, str] = self.get_paths()

    def get_paths(self) -> dict[str, str]:
        paths: dict[str, str] = {}

        # configurations
        paths["snapshot_path"] = self.base_output_path

        # evaluation outputs
        paths["dev_gold_path"] = self.base_output_path + "/dev.gold.json"
        paths["dev_pred_path"] = self.base_output_path + "/dev.pred.json"
        paths["dev_eval_path"] = self.base_output_path + "/dev.eval.json"
        paths["test_gold_path"] = self.base_output_path + "/test.gold.json"
        paths["test_pred_path"] = self.base_output_path + "/test.pred.json"
        paths["test_eval_path"] = self.base_output_path + "/test.eval.json"

        return paths

    def setup_dataset(
        self,
        extractor: LLMNER,
        documents: list[Document],
        split: str
    ) -> None:
        # Cache the gold annotations for evaluation
        gold_path: str = self.paths[f"{split}_gold_path"]
        if not os.path.exists(gold_path):
            gold_documents: list[Document] = []
            for document in tqdm(documents, desc="dataset setup"):
                gold_doc: Document = copy.deepcopy(document)
                gold_documents.append(gold_doc)
            utils.write_json(gold_path, gold_documents)
            logger.info(f"Saved the gold annotations for evaluation in {gold_path}")

    def save_extractor(self, extractor: LLMNER) -> None:
        extractor.save(snapshot_path=self.paths["snapshot_path"])

    def evaluate(
        self,
        extractor: LLMNER,
        documents: list[Document],
        split: str,
        #
        prediction_only: bool = False,
        get_scores_only: bool = False
    ) -> dict[str, Any] | None:

        # Apply the extractor
        result_documents: list[Document] = []
        for document in tqdm(
            documents,
            total=len(documents),
            desc="extraction steps"
        ):
            result_document: Document = extractor.extract(
                document=document,
            )
            result_documents.append(result_document)

        # Save the prediction results
        utils.write_json(self.paths[f"{split}_pred_path"], result_documents)

        # Save the prompt-response pairs in plain text
        with open(
            self.paths[f"{split}_pred_path"].replace(".json", ".txt"), "w"
        ) as f:
            for result_doc in result_documents:
                doc_key: str = result_doc["doc_key"]
                prompt: str = result_doc["ner_prompt"]
                generated_text: str = result_doc["ner_generated_text"]
                f.write("-------------------------------------\n\n")
                f.write(f"DOC_KEY: {doc_key}\n\n")
                f.write("PROMPT:\n")
                f.write(prompt + "\n\n")
                f.write("GENERATED TEXT:\n")
                f.write(generated_text + "\n\n")
                f.flush()

        if prediction_only:
            return

        # Calculate the evaluation scores
        scores: dict[str, Any] = evaluation.ner.fscore(
            pred_path=self.paths[f"{split}_pred_path"],
            gold_path=self.paths[f"{split}_gold_path"]
        )

        if get_scores_only:
            return scores

        # Save the evaluation scores
        utils.write_json(self.paths[f"{split}_eval_path"], scores)
        logger.info(utils.pretty_format_dict(scores))
        return scores
