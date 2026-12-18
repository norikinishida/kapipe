from __future__ import annotations

from collections import defaultdict
from collections import OrderedDict
from multiprocessing.context import SpawnContext
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
import copy
import logging
import math
import os
import queue
import random
import time
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn import Parameter
from transformers import AutoModel
from transformers import AutoTokenizer
from transformers import PreTrainedModel, PreTrainedTokenizer, BatchEncoding
from transformers.modeling_outputs import ModelOutput
from opt_einsum import contract
import torch.multiprocessing as mp
from tqdm import tqdm
from tqdm.autonotebook import trange
import jsonlines

from .. import evaluation
from .. import utils
from ..datatypes import (
    Document,
    Mention,
    Entity,
    EntityPage,
    EntityPassage,
    CandEntKeyInfo,
    CandidateEntitiesForDocument
)
from ..nn_utils import get_optimizer2, get_scheduler2
from ..passage_retrieval import ApproximateNearestNeighborSearch
from ..resources import resolve_snapshot_path
from ..utils import BestScoreHolder
from .base import BaseEDRetriever


logger: logging.Logger = logging.getLogger(__name__)


class BlinkBiEncoder(BaseEDRetriever):
    """
    A class for entity disambiguation (candidate retrieval) using the BLINK Bi-Encoder (Wu et al., 2020).
    """

    @classmethod
    def from_identifier(
        cls,
        identifier: str,
        device: str = "cuda",
    ) -> "BlinkBiEncoder":

        # Resolve the public identifier to the corresponding local snapshot
        snapshot_path: str = resolve_snapshot_path(
            component_name="ed_retrieval",
            method_name="blink_bi_encoder",
            identifier=identifier,
        )

        # Load the retriever from the resolved snapshot
        retriever: BlinkBiEncoder = cls.from_snapshot(
            snapshot_path=snapshot_path,
            device=device,
        )

        # Store the public identifier for later inspection
        retriever.identifier = identifier

        return retriever

    @classmethod
    def from_snapshot(
        cls,
        snapshot_path: str,
        device: str = "cuda",
    ) -> "BlinkBiEncoder":

        # Define the default paths for the resources in the snapshot
        model_path: str = snapshot_path + "/model.pt"
        component_config_path: str = snapshot_path + "/component_config.json"
        entity_dict_path: str = snapshot_path + "/entity_dict.json"
        entity_vectors_path: str = snapshot_path + "/entity_vectors.npy"

        # Load the component configuration
        component_config: dict[str, Any] = utils.read_json(component_config_path)
        logger.info(f"Loaded component configuration from {component_config_path}")
        logger.info(utils.pretty_format_dict(component_config))

        # Initialize the retriever from explicit snapshot resources
        retriever: BlinkBiEncoder = cls(
            # Internal
            **component_config,
            entity_dict_path=entity_dict_path,
            # Optional
            device=device,
        )

        # Store the snapshot path for later inspection
        retriever.snapshot_path = snapshot_path

        # Load trained model parameters from the snapshot
        retriever.model.load_state_dict(
            torch.load(model_path, map_location=torch.device("cpu")),
            strict=False
        )
        logger.info(f"Loaded model parameters from {model_path}")

        # Load precomputed entity vectors from the snapshot
        retriever.precomputed_entity_vectors = np.load(entity_vectors_path)
        logger.info(f"Loaded precomputed entity vectors from {entity_vectors_path}")

        # Move the model again after loading parameters
        retriever.model.to(retriever.model.device)

        return retriever

    def __init__(
        self,
        # Internal
        model_name: str,
        bert_pretrained_model_name_or_path: str,
        max_seg_len: int,
        entity_seq_length: int,
        entity_dict_path: str,
        # Optional
        device: str = "cuda",
        **unused_kwargs: object,
    ) -> None:
        logger.info("########## BlinkBiEncoder Initialization Starts ##########")

        self.model_name: str = model_name
        self.bert_pretrained_model_name_or_path: str = bert_pretrained_model_name_or_path
        self.max_seg_len: int = max_seg_len
        self.entity_seq_length: int = entity_seq_length

        # Load the entity dictionary
        logger.info(f"Loading entity dictionary from {entity_dict_path}")
        self.entity_dict: dict[str, EntityPage] = {
            epage["entity_id"]: epage
            for epage in utils.read_json(entity_dict_path)
        }
        logger.info(
            "Completed loading of entity dictionary with "
            f"{len(self.entity_dict)} entities from {entity_dict_path}"
        )

        # Initialize the model
        if self.model_name == "blink_bi_encoder_model":
            self.model: BlinkBiEncoderModel = BlinkBiEncoderModel(
                bert_pretrained_model_name_or_path=(
                    self.bert_pretrained_model_name_or_path
                ),
                max_seg_len=self.max_seg_len,
                entity_seq_length=self.entity_seq_length,
                device=device,
            )
        else:
            raise Exception(f"Invalid model_name: {self.model_name}")

        # Show parameter shapes
        # logger.info("Model parameters:")
        # for name, param in self.model.named_parameters():
        #     logger.info(f"{name}: {tuple(param.shape)}")

        # Move the model to the specified device
        self.model.to(self.model.device)

        # Initialize Approximate Nearest Neighbor search tool
        # It might be better to select a different GPU ID for indexing
        # from the GPU ID of the BLINK model to avoid OOM error
        self.anns: ApproximateNearestNeighborSearch = ApproximateNearestNeighborSearch(gpu_id=0) # TODO: Allow GPU-ID selection

        logger.info("########## BlinkBiEncoder Initialization Ends ##########")

    def save(self, snapshot_path: str, model_only: bool = False) -> None:
        """Save the model, configuration, entity dictionary, and precomputed entity vectors."""

        model_path: str = snapshot_path + "/model.pt"
        component_config_path: str = snapshot_path + "/component_config.json"
        entity_dict_path: str = snapshot_path + "/entity_dict.json"
        entity_vectors_path: str = snapshot_path + "/entity_vectors.npy"

        component_config: dict[str, Any] = {
            "model_name": self.model_name,
            "bert_pretrained_model_name_or_path": (
                self.bert_pretrained_model_name_or_path
            ),
            "max_seg_len": self.max_seg_len,
            "entity_seq_length": self.entity_seq_length,
        }

        torch.save(self.model.state_dict(), model_path)
        if not model_only:
            utils.write_json(component_config_path, component_config)
            utils.write_json(entity_dict_path, list(self.entity_dict.values()))
        np.save(entity_vectors_path, self.precomputed_entity_vectors)

    def compute_loss(
        self,
        document: Document,
        flatten_candidate_entities_for_doc: dict[str, list[CandEntKeyInfo]],
    ) -> tuple[torch.Tensor, int]:
        """Compute the loss for a single document."""

        # Switch to training mode
        self.model.train()

        ###############
        # Entity Encoding
        ###############

        # Create entity passages
        candidate_entity_passages: list[EntityPassage] = []
        for cand in flatten_candidate_entities_for_doc["flatten_candidate_entities"]:
            entity_id: str = cand["entity_id"]
            epage: EntityPage = self.entity_dict[entity_id]
            canonical_name: str = epage["canonical_name"]
            # synonyms = epage["synonyms"]
            description: str = epage["description"]
            entity_passage: EntityPassage = {
                "entity_id": entity_id,
                "title": canonical_name,
                "text": description,
            }
            candidate_entity_passages.append(entity_passage)

        # Preprocess entities
        preprocessed_data_e: dict[str, Any] = self.model.preprocess_entities(
            candidate_entity_passages=candidate_entity_passages
        )

        # Tensorize entities
        model_input_e: dict[str, Any] = self.model.tensorize_entities(
            preprocessed_data=preprocessed_data_e,
            compute_loss=True
        )

        # Encode entities
        # (n_candidates, hidden_dim)
        candidate_entity_vectors: torch.Tensor = self.model.encode_entities(**model_input_e)         

        ###############
        # Mention Encoding
        ###############

        # Preprocess mentions
        preprocessed_data_m: dict[str, Any] = self.model.preprocess_mentions(document=document)

        # Tensorize mentions
        model_input_m: dict[str, Any] = self.model.tensorize_mentions(
            preprocessed_data=preprocessed_data_m,
            compute_loss=True
        )

        # Encode mentions
        # (n_mentions, hidden_dim)
        mention_vectors: torch.Tensor = self.model.encode_mentions(**model_input_m)

        ###############
        # Scoring
        ###############

        # Preprocess for scoring
        preprocessed_data: dict[str, Any] = self.model.preprocess_for_scoring(
            mentions=document["mentions"],
            candidate_entity_passages=candidate_entity_passages
        )

        # Tensorize for scoring
        model_input: dict[str, Any] = self.model.tensorize_for_scoring(
            preprocessed_data=preprocessed_data,
            compute_loss=True
        )

        # Compute scores
        model_output: ModelOutput = self.model.forward_for_scoring(
            mention_vectors=mention_vectors,
            candidate_entity_vectors=candidate_entity_vectors,
            **model_input
        )

        return (
            model_output.loss,
            model_output.n_mentions
        )

    def make_index(
        self,
        use_precomputed_entity_vectors: bool = False,
    ) -> None:
        """Build the index for Approximate Nearest Neighbor Search (ANNS) based on the entity vectors."""
        with torch.no_grad():
            # Switch to inference mode
            self.model.eval()
            start_time: float = time.time()

            # Create entity passages
            logger.info(f"Building passages for {len(self.entity_dict)} entities ...")
            entity_passages: list[EntityPassage] = []
            for entity_id, epage in self.entity_dict.items():
                canonical_name: str = epage["canonical_name"]
                # synonyms = epage["synonyms"]
                description: str = epage["description"]
                entity_passage: EntityPassage = {
                    "entity_id": entity_id,
                    "title": canonical_name,
                    "text": description,
                }
                entity_passages.append(entity_passage)

            # Preprocess, tensorize, and encode entities
            if use_precomputed_entity_vectors:
                entity_vectors: np.ndarray = self.precomputed_entity_vectors
            else:
                logger.info(f"Encoding {len(entity_passages)} entities ...")
                pool: dict[str, Any] = self.model.start_multi_process_pool()
                entity_vectors = self.model.encode_multi_process(entity_passages, pool)
                self.model.stop_multi_process_pool(pool)
                self.model.to(self.model.device)

            # Make ANNS index
            logger.info(f"Indexing {len(entity_vectors)} entities ...")
            self.anns.make_index(
                passage_vectors=entity_vectors,
                passage_metadatas=[
                    {
                        "entity_id": p["entity_id"],
                        "title": p["title"],
                    }
                    for p in entity_passages
                ]
            )

            self.precomputed_entity_vectors: np.ndarray = entity_vectors

            end_time: float = time.time()
            span_time: float = end_time - start_time
            span_time /= 60.0
            logger.info("Completed indexing")
            logger.info(f"Time: {span_time} min.")

    def search(
        self,
        document: Document,
        retrieval_size: int,
    ) -> tuple[
        Document, CandidateEntitiesForDocument
    ]:
        """Retrieve candidate entities for each mention in a single document."""
        with torch.no_grad():
            # Switch to inference mode
            self.model.eval()

            # Skip prediction if no mention appears
            if len(document["mentions"]) == 0:
                result_document: Document = copy.deepcopy(document)
                result_document["entities"] = []
                candidate_entities_for_doc: CandidateEntitiesForDocument = {
                   "doc_key": result_document["doc_key"],
                   "candidate_entities": []
                }
                return result_document, candidate_entities_for_doc

            # Preprocess mentions
            preprocessed_data_m: dict[str, Any] = self.model.preprocess_mentions(document=document)

            # Tensorize mentions
            model_input_m: dict[str, Any] = self.model.tensorize_mentions(
                preprocessed_data=preprocessed_data_m,
                compute_loss=False
            )

            # Encode mentions
            # (n_mentions, hidden_dim)
            mention_vectors: torch.Tensor = self.model.encode_mentions(**model_input_m)

            # Apply Approximate Nearest Neighbor Search
            #   (n_mentions, retrieval_size),
            #   (n_mentions, retrieval_size),
            #   (n_mentions, retrieval_size)
            mention_pred_entity_metadatas: list[list[dict[str, Any]]]
            retrieval_scores: list[list[float]]
            (
                _,
                mention_pred_entity_metadatas,
                retrieval_scores
            ) = self.anns.search(
                query_vectors=mention_vectors.cpu().numpy(),
                top_k=retrieval_size
            )
            mention_pred_entity_names: list[list[str]] = [
                [y["title"] for y in ys]
                for ys in mention_pred_entity_metadatas
            ]
            mention_pred_entity_ids: list[list[str]] = [
                [y["entity_id"] for y in ys]
                for ys in mention_pred_entity_metadatas
            ]

            # Structurize the retrieved entity IDs for each mention in the document
            mentions: list[Mention] = []
            for m_i in range(len(preprocessed_data_m["mentions"])):
                mentions.append({"entity_id": mention_pred_entity_ids[m_i][0]})

            # Aggregate mentions based on the entity IDs
            entities: list[Entity] = utils.aggregate_mentions_to_entities(
                document=document,
                mentions=mentions
            )

            # Use the actual number of retrieved entities because ANNS may reduce
            # top_k when the index contains fewer entities than the requested
            # retrieval size.
            actual_retrieval_size: int = len(mention_pred_entity_ids[0])

            # Structurize the retrieved candidate entities for each mention
            # in the document.
            candidate_entities_for_mentions: list[list[CandEntKeyInfo]] = []
            n_mentions: int = len(mention_pred_entity_ids)
            # assert len(mention_pred_entity_ids[0]) == retrieval_size
            for m_i in range(n_mentions):
                # Create candidate entities for the one mention
                lst_cand_ent: list[CandEntKeyInfo] = []

                # Add all candidates that were actually returned by ANNS
                for c_i in range(actual_retrieval_size):
                    cand_ent: CandEntKeyInfo = {
                        "entity_id": mention_pred_entity_ids[m_i][c_i],
                        "canonical_name": mention_pred_entity_names[m_i][c_i],
                        "score": float(retrieval_scores[m_i][c_i]),
                    }
                    lst_cand_ent.append(cand_ent)

                # Add the candidates for this mention
                candidate_entities_for_mentions.append(lst_cand_ent)

            # Integrate the retrieved candidate entities into the document
            result_document = copy.deepcopy(document)
            for m_i in range(len(result_document["mentions"])):
                result_document["mentions"][m_i].update(mentions[m_i])
            result_document["entities"] = entities
            candidate_entities_for_doc = {
                "doc_key": result_document["doc_key"],
                "candidate_entities": candidate_entities_for_mentions
            }

            return result_document, candidate_entities_for_doc


#####################
# Trainer (Evaluator), Model, Preprocessor
#####################


class BlinkBiEncoderTrainer:
    """
    Trainer class for Blink Bi-Encoder retriever.
    Handles training loop, evaluation, model saving, and early stopping.
    """
    def __init__(self, base_output_path: str) -> None:
        self.base_output_path: str = base_output_path
        self.paths: dict[str, str] = self.get_paths()

    def get_paths(self) -> dict[str, str]:
        return {
            # configurations
            "snapshot_path": self.base_output_path,
            # training outputs
            "train_losses_path": f"{self.base_output_path}/train.losses.jsonl",
            "dev_evals_path": f"{self.base_output_path}/dev.eval.jsonl",
            # evaluation outputs
            "dev_gold_path": f"{self.base_output_path}/dev.gold.json",
            "dev_pred_path": f"{self.base_output_path}/dev.pred.json",
            "dev_pred_retrieval_path": f"{self.base_output_path}/dev.pred_candidate_entities.json",
            "dev_eval_path": f"{self.base_output_path}/dev.eval.json",
            "test_gold_path": f"{self.base_output_path}/test.gold.json",
            "test_pred_path": f"{self.base_output_path}/test.pred.json",
            "test_pred_retrieval_path": f"{self.base_output_path}/test.pred_candidate_entities.json",
            "test_eval_path": f"{self.base_output_path}/test.eval.json",
            # For the reranking-model training in the later stage, we need to annotate candidate entities also for the training set
            "train_pred_path": f"{self.base_output_path}/train.pred.json",
            "train_pred_retrieval_path": f"{self.base_output_path}/train.pred_candidate_entities.json",
        }

    def setup_dataset(
        self,
        retriever: BlinkBiEncoder,
        documents: list[Document],
        split: str
    ) -> None:
        # Cache the gold annotations for evaluation
        gold_path: str = self.paths[f"{split}_gold_path"]
        if not os.path.exists(gold_path):
            # Extract all concepts from the entity dictionary
            kb_entity_ids: set[str] = set(list(retriever.entity_dict.keys()))
            gold_documents: list[Document] = []
            for document in tqdm(documents, desc="dataset setup"):
                gold_doc: Document = copy.deepcopy(document)
                for m_i, mention in enumerate(document["mentions"]):
                    # Mark whether the gold entity is included in the entity dictionary (KB)
                    in_kb: bool = mention["entity_id"] in kb_entity_ids
                    gold_doc["mentions"][m_i]["in_kb"] = in_kb
                gold_documents.append(gold_doc)
            utils.write_json(gold_path, gold_documents)
            logger.info(f"Saved the gold annotations for evaluation in {gold_path}")

    def train(
        self,
        retriever: BlinkBiEncoder,
        train_documents: list[Document],
        dev_documents: list[Document],
        #
        retrieval_size: int,
        n_candidate_entities: int,
        max_epoch: int,
        batch_size: int,
        gradient_accumulation_steps: int,
        warmup_ratio: float,
        bert_learning_rate: float,
        task_learning_rate: float,
        adam_eps: float,
        max_grad_norm: float,
        n_steps_for_monitoring: int,
        n_steps_for_validation: int,
        max_patience: int,
        **unused_kwargs: object,
    ) -> None:
        ##################
        # Setup
        ##################

        train_doc_indices: np.ndarray = np.arange(len(train_documents))

        n_train: int = len(train_doc_indices)
        total_update_steps: int = n_train * max_epoch // (batch_size * gradient_accumulation_steps)
        warmup_steps: int = int(total_update_steps * warmup_ratio)

        logger.info("Number of training documents: %d" % n_train)
        logger.info("Number of epochs: %d" % max_epoch)
        logger.info("Batch size: %d" % batch_size)
        logger.info("Gradient accumulation steps: %d" % gradient_accumulation_steps)
        logger.info("Total update steps: %d" % total_update_steps)
        logger.info("Warmup steps: %d" % warmup_steps)

        optimizer: torch.optim.Optimizer = get_optimizer2(
            model=retriever.model,
            bert_learning_rate=bert_learning_rate,
            task_learning_rate=task_learning_rate,
            adam_eps=adam_eps,
        )
        scheduler: torch.optim.lr_scheduler.LambdaLR = get_scheduler2(
            optimizer=optimizer,
            total_update_steps=total_update_steps,
            warmup_steps=warmup_steps
        )

        writer_train: jsonlines.Writer = jsonlines.Writer(
            open(self.paths["train_losses_path"], "w"),
            flush=True
        )
        writer_dev: jsonlines.Writer = jsonlines.Writer(
            open(self.paths["dev_evals_path"], "w"),
            flush=True
        )

        bestscore_holder: BestScoreHolder = BestScoreHolder(scale=1.0)
        bestscore_holder.init()

        ##################
        # Initial Validation
        ##################

        # Build index
        retriever.make_index()

        # Evaluate the retriever
        scores: dict[str, Any] | None = self.evaluate(
            retriever=retriever,
            documents=dev_documents,
            split="dev",
            retrieval_size=retrieval_size,
            #
            get_scores_only=True
        )
        scores.update({"epoch": 0, "step": 0})
        writer_dev.write(scores)
        logger.info(utils.pretty_format_dict(scores))

        # Set the best validation score
        bestscore_holder.compare_scores(scores["inkb_accuracy"]["accuracy"], 0)

        # Save
        retriever.save(snapshot_path=self.paths["snapshot_path"])
        logger.info(f"Saved config, entity dictionary, model, and entity vectors to {self.paths['snapshot_path']}")

        ##################
        # Training Loop
        ##################

        bert_param: list[Parameter]
        task_param: list[Parameter]
        bert_param, task_param = retriever.model.get_params()
        retriever.model.zero_grad()
        step: int = 0
        batch_i: int = 0

        # Variables for reporting
        loss_accum: float = 0.0
        accum_count: int = 0

        progress_bar: tqdm = tqdm(total=total_update_steps, desc="training steps")

        for epoch in range(1, max_epoch + 1):

            perm: np.ndarray = np.random.permutation(n_train)

            # Negative Sampling
            # For each epoch, we generate candidate entities for each document
            # Note that candidate entities are generated per document
            # list[dict[str, list[CandEntKeyInfo]]]
            # if not retriever.index_made:
            #     retriever.make_index()
            flatten_candidate_entities: list[dict[str, list[CandEntKeyInfo]]] = self._generate_flatten_candidate_entities(
                retriever=retriever,
                documents=train_documents,
                n_candidate_entities=n_candidate_entities,
            )

            for instance_i in range(0, n_train, batch_size):

                ##################
                # Forward
                ##################

                batch_i += 1

                # Initialize loss
                batch_loss: float | torch.Tensor = 0.0
                actual_batchsize: int | float = 0
                actual_total_mentions: int | float = 0

                for doc_i in train_doc_indices[perm[instance_i: instance_i + batch_size]]:
                    # Forward and compute loss
                    one_loss: torch.Tensor
                    n_valid_mentions: int
                    one_loss, n_valid_mentions = retriever.compute_loss(
                        document=train_documents[doc_i],
                        flatten_candidate_entities_for_doc=flatten_candidate_entities[doc_i]
                    )

                    # Accumulate the loss
                    batch_loss = batch_loss + one_loss
                    actual_batchsize += 1
                    actual_total_mentions += n_valid_mentions

                # Average the loss
                actual_batchsize = float(actual_batchsize)
                actual_total_mentions = float(actual_total_mentions)
                batch_loss = batch_loss / actual_total_mentions # loss per mention

                ##################
                # Backward
                ##################

                batch_loss = batch_loss / gradient_accumulation_steps
                batch_loss.backward()

                # Accumulate for reporting
                loss_accum += float(batch_loss.cpu())
                accum_count += 1

                if batch_i % gradient_accumulation_steps == 0:

                    ##################
                    # Update
                    ##################

                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            bert_param,
                            max_grad_norm,
                        )
                        torch.nn.utils.clip_grad_norm_(
                            task_param,
                            max_grad_norm,
                        )

                    optimizer.step()
                    scheduler.step()

                    retriever.model.zero_grad()

                    step += 1
                    progress_bar.update()
                    progress_bar.refresh()

                if (
                    (instance_i + batch_size >= n_train)
                    or
                    (
                        (batch_i % gradient_accumulation_steps == 0)
                        and
                        (step % n_steps_for_monitoring == 0)
                    )
                ):

                    ##################
                    # Report
                    ##################

                    report: dict[str, Any] = {
                        "step": step,
                        "epoch": epoch,
                        "step_progress": "%d/%d" % (step, total_update_steps),
                        "step_progress(ratio)": float(step) / total_update_steps * 100.0,
                        "one_epoch_progress": "%d/%d" % (instance_i + actual_batchsize, n_train),
                        "one_epoch_progress(ratio)": float(instance_i + actual_batchsize) / n_train * 100.0,
                        "loss": loss_accum / accum_count,
                        "max_valid_inkb_acc": bestscore_holder.best_score,
                        "patience": bestscore_holder.patience
                    }
                    writer_train.write(report)
                    logger.info(utils.pretty_format_dict(report))
                    loss_accum = 0.0
                    accum_count = 0

                if (
                    (instance_i + batch_size >= n_train)
                    or
                    (
                        (batch_i % gradient_accumulation_steps == 0)
                        and
                        (n_steps_for_validation > 0)
                        and
                        (step % n_steps_for_validation == 0)
                    )
                ):

                    ##################
                    # Validation
                    ##################

                    # Build index
                    retriever.make_index()

                    # Evaluate the retriever
                    scores = self.evaluate(
                        retriever=retriever,
                        documents=dev_documents,
                        split="dev",
                        retrieval_size=retrieval_size,
                        #
                        get_scores_only=True
                    )
                    scores.update({"epoch": epoch, "step": step})
                    writer_dev.write(scores)
                    logger.info(utils.pretty_format_dict(scores))

                    # Update the best validation score
                    did_update: bool = bestscore_holder.compare_scores(
                        scores["inkb_accuracy"]["accuracy"],
                        epoch
                    )
                    logger.info("[Step %d] Max validation InKB accuracy: %f" % (step, bestscore_holder.best_score))

                    # Save the model
                    if did_update:
                        retriever.save(
                            snapshot_path=self.paths["snapshot_path"],
                            model_only=True
                        )
                        logger.info(f"Saved model and entity vectors to {self.paths['snapshot_path']}")

                    ##################
                    # Termination Check
                    ##################

                    if bestscore_holder.patience >= max_patience:
                        writer_train.close()
                        writer_dev.close()
                        progress_bar.close()
                        return

        writer_train.close()
        writer_dev.close()
        progress_bar.close()


    def _generate_flatten_candidate_entities(
        self,
        retriever: BlinkBiEncoder,
        documents: list[Document],
        n_candidate_entities: int,
    ) -> list[dict[str, list[CandEntKeyInfo]]]:
        logger.info("Generating candidate entities for training ...")
        start_time: float = time.time()

        RETRIEVAL_SIZE: int = 10 # the number of retrieved entities for each mention

        flatten_candidate_entities: list[dict[str, list[CandEntKeyInfo]]] = []

        # Predict candidate entities for each mention in each document
        candidate_entities: list[CandidateEntitiesForDocument] = []
        for document in tqdm(documents, desc="retrieval steps"):
            candidate_entities_for_doc: CandidateEntitiesForDocument
            _, candidate_entities_for_doc = retriever.search(
                document=document,
                retrieval_size=RETRIEVAL_SIZE
            )
            candidate_entities.append(candidate_entities_for_doc)

        all_entity_ids: set[str] = set(list(retriever.entity_dict.keys()))
        n_total_mentions: int = 0
        n_inbatch_negatives: int = 0
        n_hard_negatives: int = 0
        n_nonhard_negatives: int = 0

        for document, candidate_entities_for_doc in tqdm(
            zip(documents, candidate_entities),
            total=len(documents),
            desc="candidate generation"
        ):
            # Aggregate gold entities for the mentions in the document
            gold_entity_ids: list[str] = list(set([m["entity_id"] for m in document["mentions"]]))
            assert len(gold_entity_ids) <= n_candidate_entities

            tuples: list[tuple[str, int, float]] | list[tuple[str, float]] = [(eid, 0, float("inf")) for eid in gold_entity_ids]

            n_mentions: int = len(document["mentions"])
            n_total_mentions += n_mentions
            n_inbatch_negatives += (len(gold_entity_ids) - 1) * n_mentions

            # Aggregate hard-negative and non-hard-negative entities for the mentions in the document
            # Hard Negatives = entities whose scores are greater than the retrieval score for the gold entity
            for mention, candidate_entities_for_mention in zip(
                document["mentions"],
                candidate_entities_for_doc["candidate_entities"]
            ):
                # Identify the retrieval score of the gold entity for the mention
                gold_entity_id: str = mention["entity_id"]
                gold_score: float = next(
                    (
                        c["score"] for c in candidate_entities_for_mention
                        if c["entity_id"] == gold_entity_id
                    ),
                    -1.0
                )

                # Split the retrieved entities into hard negatives and non-hard negatives
                hard_negative_tuples: list[tuple[str, int, float]] = [
                    (c["entity_id"], 1, c["score"])
                    for c in candidate_entities_for_mention
                    if c["score"] >= gold_score and c["entity_id"] != gold_entity_id
                ]
                non_hard_negative_tuples: list[tuple[str, int, float]] = [
                    (c["entity_id"], 2, c["score"])
                    for c in candidate_entities_for_mention
                    if c["score"] < gold_score
                ]

                n_hard_negatives += len(hard_negative_tuples)
                n_nonhard_negatives += len(non_hard_negative_tuples)

                tuples.extend(hard_negative_tuples + non_hard_negative_tuples)

            # Now, `tuples` contains the gold, hard-negative, and non-hard-negative entities

            # Sort the entities based on the types and then scores
            tuples = sorted(tuples, key=lambda x: (x[1], -x[2]))

            # Remove duplicate entities
            id_to_score: dict[str, float] = {}
            for eid, _, score in tuples:
                if eid not in id_to_score:
                    id_to_score[eid] = score
            tuples = list(id_to_score.items())

            # Select top-k entities
            tuples = tuples[:n_candidate_entities]

            # Sample entities randomly if the number of candidates is less than the specified number
            N: int = n_candidate_entities
            M: int = len(tuples)
            if N - M > 0:
                # Identify entities that are not contained in the current candidates
                possible_entity_ids: list[str] = list(
                    all_entity_ids - set([eid for (eid,score) in tuples])
                )

                # Perform random sampling to get additinal candidate entities
                additional_entity_ids: list[str] = random.sample(possible_entity_ids, N - M)
                additional_tuples: list[tuple[str, float]] = [
                    (eid, 0.0) for eid in additional_entity_ids
                ]

                tuples.extend(additional_tuples)

            # Create an output object
            flatten_candidate_entities_for_doc: dict[str, list[CandEntKeyInfo]] = {
                "flatten_candidate_entities": [
                    {
                        "entity_id": eid,
                        "score": score
                    }
                    for (eid, score) in tuples
                ]
            }
            flatten_candidate_entities.append(flatten_candidate_entities_for_doc)

        end_time: float = time.time()
        span_time: float = end_time - start_time
        span_time /= 60.0

        logger.info(f"Avg. in-batch negatives (per mention): {float(n_inbatch_negatives) / n_total_mentions}")
        logger.info(f"Avg. hard negatives (per mention): {float(n_hard_negatives) / n_total_mentions}")
        logger.info(f"Avg. non-hard negatives (per mention): {float(n_nonhard_negatives) / n_total_mentions}")
        logger.info(f"Time: {span_time} min.")

        return flatten_candidate_entities

    def evaluate(
        self,
        retriever: BlinkBiEncoder,
        documents: list[Document],
        split: str,
        retrieval_size: int,
        #
        prediction_only: bool = False,
        get_scores_only: bool = False,
    ) -> dict[str, Any] | None:
        # Apply the retriever
        result_documents: list[Document] = []
        candidate_entities: list[CandidateEntitiesForDocument] = []
        for document in tqdm(documents, desc="retrieval steps"):
            result_document: Document
            candidate_entities_for_doc: CandidateEntitiesForDocument
            result_document, candidate_entities_for_doc = retriever.search(
                document=document,
                retrieval_size=retrieval_size
            )
            result_documents.append(result_document)
            candidate_entities.append(candidate_entities_for_doc)

        # Save the retrieved results
        utils.write_json(self.paths[f"{split}_pred_path"], result_documents)
        utils.write_json(
            self.paths[f"{split}_pred_retrieval_path"],
            candidate_entities
        )

        if prediction_only:
            return

        # Calculate the evaluation scores
        scores: dict[str, Any] = evaluation.ed.accuracy(
            pred_path=self.paths[f"{split}_pred_path"],
            gold_path=self.paths[f"{split}_gold_path"],
            inkb=True,
            skip_normalization=True
        )
        scores.update(evaluation.ed.fscore(
            pred_path=self.paths[f"{split}_pred_path"],
            gold_path=self.paths[f"{split}_gold_path"],
            inkb=True,
            skip_normalization=True
        ))
        scores.update(evaluation.ed.recall_at_k(
            pred_path=self.paths[f"{split}_pred_retrieval_path"],
            gold_path=self.paths[f"{split}_gold_path"],
            inkb=True
        ))

        if get_scores_only:
            return scores

        # Save the evaluation scores
        utils.write_json(self.paths[f"{split}_eval_path"], scores)
        logger.info(utils.pretty_format_dict(scores))
        return scores


class MentionTuple(NamedTuple):
    span: tuple[int, int]
    name: str
    entity_type: str
    entity_id: str | None


class EntityTuple(NamedTuple):
    mention_indices: list[int]
    entity_type: str
    entity_id: str


class BlinkBiEncoderModel(nn.Module):

    def __init__(
        self,
        bert_pretrained_model_name_or_path: str,
        max_seg_len: int,
        entity_seq_length: int,
        device: str = "cuda",
    ) -> None:
        super().__init__()

        ########################
        # Hyper parameters
        ########################

        self.bert_pretrained_model_name_or_path: str = bert_pretrained_model_name_or_path
        self.max_seg_len: int = max_seg_len
        self.entity_seq_length: int = entity_seq_length
        self.device: str = device

        ########################
        # Components
        ########################

        # BERT, tokenizer
        self.bert_m: PreTrainedModel
        self.tokenizer: PreTrainedTokenizer
        self.bert_m, self.tokenizer = self._initialize_bert_and_tokenizer(
            pretrained_model_name_or_path=self.bert_pretrained_model_name_or_path
        )
        self.bert_e: PreTrainedModel
        self.bert_e, _ = self._initialize_bert_and_tokenizer(
            pretrained_model_name_or_path=self.bert_pretrained_model_name_or_path
        )

        # Dimensionality
        self.hidden_dim: int = self.bert_m.config.hidden_size

        self.linear: nn.Linear = nn.Linear(2 * self.hidden_dim, self.hidden_dim)

        ######
        # Preprocessor
        ######

        self.preprocessor: BlinkBiEncoderPreprocessor = BlinkBiEncoderPreprocessor(
            tokenizer=self.tokenizer,
            max_seg_len=self.max_seg_len,
            entity_seq_length=self.entity_seq_length
        )
        
        ######
        # Loss Function
        ######

        self.loss_function: nn.CrossEntropyLoss = nn.CrossEntropyLoss(reduction="none")

    def _initialize_bert_and_tokenizer(
        self,
        pretrained_model_name_or_path: str
    ) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
        bert: PreTrainedModel = AutoModel.from_pretrained(
            pretrained_model_name_or_path,
            return_dict=True
        )
        tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            additional_special_tokens=None
        )
        return bert, tokenizer

    ########################
    # For optimization
    ########################

    def get_params(self, named: bool = False) -> tuple[
        list[Parameter | tuple[str, Parameter]],
        list[Parameter | tuple[str, Parameter]]
    ]:
        bert_based_param: list[Parameter | tuple[str, Parameter]]
        task_param: list[Parameter | tuple[str, Parameter]]
        bert_based_param, task_param = [], []
        for name, param in self.named_parameters():
            if name.startswith('bert'):
                to_add: Parameter | tuple[str, Parameter] = (name, param) if named else param
                bert_based_param.append(to_add)
            else:
                to_add = (name, param) if named else param
                task_param.append(to_add)
        return bert_based_param, task_param

    ################
    # Forward pass (entity encoding)
    ################

    def preprocess_entities(self, candidate_entity_passages: list[EntityPassage]) -> dict[str, Any]:
        return self.preprocessor.preprocess_entities(
            candidate_entity_passages=candidate_entity_passages
        )
 
    def tensorize_entities(
        self,
        preprocessed_data: dict[str, Any],
        compute_loss: bool,
        target_device: str | None = None
    ) -> dict[str, Any]:
        # XXX
        if target_device is None:
            device: str = self.device
        else:
            device = target_device

        model_input: dict[str, Any] = {}

        model_input["compute_loss"] = compute_loss

        # (batch_size, entity_seq_length)
        model_input["segments_id"] = torch.tensor(
            preprocessed_data["bert_input"]["segments_id"],
            # device=self.device # XXX
            device=device # XXX
        )

        # (batch_size, entity_seq_length)
        model_input["segments_mask"] = torch.tensor(
            preprocessed_data["bert_input"]["segments_mask"],
            # device=self.device # XXX
            device=device # XXX
        )

        return model_input

    def encode_entities(
        self,
        segments_id: torch.Tensor,
        segments_mask: torch.Tensor,
        compute_loss: bool
    ) -> torch.Tensor:
        """
        Shapes
        ----------
        segments_id : (batch_size, entity_seq_length)
        segments_mask : (batch_size, entity_seq_length)
        Output : (batch_size, hidden_dim)
        """
        # Encode tokens by BERT
        # (batch_size, entity_seq_length, hidden_dim)
        segments_vec: torch.Tensor = self.encode_tokens_for_entities(
            segments_id=segments_id,
            segments_mask=segments_mask
        )

        # Get [CLS] vectors
        # (batch_size, hidden_dim)
        entity_vectors: torch.Tensor = segments_vec[:, 0, :]

        return entity_vectors

    ################
    # Forward pass (mention encoding)
    ################

    def preprocess_mentions(self, document: Document) -> dict[str, Any]:
        return self.preprocessor.preprocess_mentions(
            document=document,
        )

    def tensorize_mentions(self, preprocessed_data: dict[str, Any], compute_loss: bool) -> dict[str, Any]:
        model_input: dict[str, Any] = {}

        model_input["compute_loss"] = compute_loss

        # (n_segments, max_seg_len)
        model_input["segments_id"] = torch.tensor(
            preprocessed_data["bert_input"]["segments_id"],
            device=self.device
        )

        # (n_segments, max_seg_len)
        model_input["segments_mask"] = torch.tensor(
            preprocessed_data["bert_input"]["segments_mask"],
            device=self.device
        )

        # (n_mentions,)
        model_input["mention_begin_token_indices"] = torch.tensor(
            preprocessed_data["mention_begin_token_indices"],
            device=self.device
        )

        # (n_mentions,)
        model_input["mention_end_token_indices"] = torch.tensor(
            preprocessed_data["mention_end_token_indices"],
            device=self.device
        )

        return model_input

    def encode_mentions(
        self,
        segments_id: torch.Tensor,
        segments_mask: torch.Tensor,
        mention_begin_token_indices: torch.Tensor,
        mention_end_token_indices: torch.Tensor,
        compute_loss: bool
    ) -> torch.Tensor:
        """
        Shapes
        ----------
        segments_id : (n_segments, max_seg_len)
        segments_mask : (n_segments, max_seg_len)
        mention_begin_token_indices : (n_mentions,)
        mention_end_token_indices : (n_mentions,)
        Output : (n_mentions, hidden_dim)
        """
        # Encode tokens by BERT
        # (n_tokens, hidden_dim)
        token_vectors: torch.Tensor = self.encode_tokens_for_mentions(
            segments_id=segments_id,
            segments_mask=segments_mask
        )

        # Compute mention vectors
        # (n_mentions, hidden_dim)
        mention_vectors: torch.Tensor = self.compute_mention_vectors(
            token_vectors=token_vectors,
            mention_begin_token_indices=mention_begin_token_indices,
            mention_end_token_indices=mention_end_token_indices
        )
        return mention_vectors

    ################
    # Forward pass (scoring)
    ################

    def preprocess_for_scoring(
        self,
        mentions: list[Mention],
        candidate_entity_passages: list[EntityPassage]
    ) -> dict[str, Any]:
        return self.preprocessor.preprocess_for_scoring(
            mentions=mentions,
            candidate_entity_passages=candidate_entity_passages
        )

    def tensorize_for_scoring(self, preprocessed_data: dict[str, Any], compute_loss: bool) -> dict[str, Any]:
        model_input: dict[str, Any] = {}

        model_input["compute_loss"] = compute_loss

        # We assume that this and `forward` functions
        #   (for scoring forward pass) is called only in training,
        #   since we use Approximate Nearest Neighbor Search library
        #   instead of the manual inter-product computation and search.
        assert compute_loss == True

        # (n_mentions,)
        model_input["mention_gold_candidate_entity_indices"] = torch.tensor(
            preprocessed_data["mention_gold_candidate_entity_indices"],
            device=self.device
        ).to(torch.long)

        return model_input

    def forward_for_scoring(
        self,
        mention_vectors: torch.Tensor,
        candidate_entity_vectors: torch.Tensor,
        compute_loss: bool,
        mention_gold_candidate_entity_indices: torch.Tensor | None = None
    ) -> ModelOutput:
        """
        Shapes
        ----------
        mention_vectors : (n_mentions, hidden_dim)
        candidate_entity_vectors : (n_candidates, hidden_dim)
        mention_gold_candidate_entity_indices : (n_mentions,)
        """
        # (n_mentions, n_candidates)
        logits: torch.Tensor = contract(
            "md,ed->me",
            mention_vectors.to(torch.float),
            candidate_entity_vectors
        )

        if not compute_loss:
            return ModelOutput(
                logits=logits
            )

        # Compute loss (summed over mentions)
        # (n_mentions,)
        loss: torch.Tensor = self.loss_function(
            logits,
            mention_gold_candidate_entity_indices
        )
        loss = loss.sum() # Scalar

        n_mentions: int = len(mention_gold_candidate_entity_indices)

        return ModelOutput(
            logits=logits,
            loss=loss,
            n_mentions=n_mentions
        )

    ################
    # Subfunctions
    ################

    def encode_tokens_for_entities(self, segments_id: torch.Tensor, segments_mask: torch.Tensor) -> torch.Tensor:
        """
        Shapes
        ----------
        segments_id : (batch_size, entity_seq_length)
        segments_mask : (batch_size, entity_seq_length)
        Output : (batch_size, entity_seq_length, hidden_dim)
        """
        bert_output: ModelOutput = self.bert_e(
            input_ids=segments_id,
            attention_mask=segments_mask,
            output_attentions=False,
            output_hidden_states=False
        )
        # (batch_size, entity_seq_length, hidden_dim)
        segments_vec: torch.Tensor = bert_output["last_hidden_state"]
        return segments_vec

    def encode_tokens_for_mentions(self, segments_id: torch.Tensor, segments_mask: torch.Tensor) -> torch.Tensor:
        """
        Shapes
        ----------
        segments_id : (n_segments, max_seg_len)
        segments_mask : (n_segments, max_seg_len)
        Output : (n_tokens, hidden_dim)
        """
        bert_output: ModelOutput = self.bert_m(
            input_ids=segments_id,
            attention_mask=segments_mask,
            output_attentions=False,
            output_hidden_states=False
        )
        # (n_segments, max_seg_len, hidden_dim)
        segments_vec: torch.Tensor = bert_output["last_hidden_state"]

        # Transform `segments_vec` to token vectors
        # (n_segments, max_seg_len)
        segments_mask_bool: torch.Tensor = segments_mask.to(torch.bool)
        # (n_tokens, hidden_dim)
        token_vectors: torch.Tensor = segments_vec[segments_mask_bool]
        return token_vectors

    def compute_mention_vectors(
        self,
        token_vectors: torch.Tensor,
        mention_begin_token_indices: torch.Tensor,
        mention_end_token_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Shapes
        ----------
        token_vectors : (n_tokens, hidden_dim)
        mention_begin_token_indices : (n_mentions,)
        mention_end_token_indices : (n_mentions,)
        Output : (n_mentions, hidden_dim)
        """
        # (n_mentions, hidden_dim)
        mention_begin_token_vectors: torch.Tensor = token_vectors[mention_begin_token_indices]
        # (n_mentions, hidden_dim)
        mention_end_token_vectors: torch.Tensor = token_vectors[mention_end_token_indices]
        # (n_mentions, 2 * hidden_dim)
        mention_vectors: torch.Tensor = torch.cat(
            [mention_begin_token_vectors, mention_end_token_vectors],
            dim=1
        )
        # (n_mentions, hidden_dim)
        mention_vectors = self.linear(mention_vectors)
        return mention_vectors

    ################
    # For multi-processing
    ################

    def start_multi_process_pool(self) -> dict[str, Any]:
        # Identify target devices
        # TODO: Allow GPU-IDs selection
        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                # With multi-GPU mode, we skip GPU-0 to avoid OOM error.
                # Here, we assume that GPU-0 is set for the BLINK model.
                target_devices: list[str] = [f"cuda:{i}" for i in range(1, torch.cuda.device_count())]
            else:
                target_devices = ["cuda:0"]
        else:
            logger.info("CUDA is not available. Starting 4 CPU workers")
            target_devices = ["cpu"] * 4
        logger.info("Start multi-process pool on devices: {}".format(", ".join(map(str, target_devices))))

        self.to("cpu")
        self.share_memory()
        ctx: SpawnContext = mp.get_context("spawn")
        input_queue: Queue = ctx.Queue()
        output_queue: Queue = ctx.Queue()
        processes: list[BaseProcess] = []

        for device_id in target_devices:
            p: BaseProcess = ctx.Process(
                target=BlinkBiEncoderModel._encode_multi_process_worker,
                args=(device_id, self, input_queue, output_queue),
                daemon=True
            )
            p.start()
            processes.append(p)

        return {
            "input": input_queue,
            "output": output_queue,
            "processes": processes
        }

    @staticmethod
    def stop_multi_process_pool(pool: dict[str, Any]) -> None:
        for p in pool["processes"]:
            p.terminate()
            
        for p in pool["processes"]:
            p.join()
            p.close()

        pool["input"].close()
        pool["output"].close()

    def encode_multi_process(self, entity_passages: list[EntityPassage], pool: dict[str, Any]) -> np.ndarray:
        CHUNK_SIZE: int = 256

        n_examples: int = len(entity_passages)
        n_processes: int = len(pool["processes"])

        chunk_size: int = min(math.ceil(n_examples / n_processes / 10), CHUNK_SIZE)

        logger.info(f"Chunk data into {math.ceil(n_examples / chunk_size)} packages of size {chunk_size}")

        input_queue: Queue = pool["input"]
        last_chunk_id: int = 0
        chunk: list[EntityPassage] = []

        for passage in entity_passages:
            chunk.append(passage)
            if len(chunk) >= chunk_size:
                input_queue.put(
                    [last_chunk_id, chunk]
                )
                last_chunk_id += 1
                chunk = []

        if len(chunk) > 0:
            input_queue.put(
                [last_chunk_id, chunk]
            )
            last_chunk_id += 1

        output_queue: Queue = pool["output"]
        results_list: list[list[int | np.ndarray]] = sorted(
            [output_queue.get() for _ in trange(last_chunk_id, desc="Chunks", disable=False)],
            key=lambda x: x[0]
        )

        embeddings: np.ndarray = np.concatenate([result[1] for result in results_list])
        # embeddings = torch.cat([result[1] for result in results_list], dim=0).numpy()
        return embeddings

    @staticmethod
    def _encode_multi_process_worker(
        target_device: str,
        model: BlinkBiEncoderModel,
        input_queue: Queue,
        results_queue: Queue
    ) -> None:
        while True:
            try:
                chunk_id: int
                chunk: list[EntityPassage]
                chunk_id, chunk = input_queue.get()
                # print(target_device, chunk_id, len(passages))

                with torch.no_grad():
                    model.eval()

                    model.to(target_device)

                    # Preprocess entities
                    preprocessed_data_e: dict[str, Any] = model.preprocess_entities(
                        candidate_entity_passages=chunk
                    )
    
                    # Tensorize entities
                    model_input_e: dict[str, Any] = model.tensorize_entities(
                        preprocessed_data=preprocessed_data_e,
                        compute_loss=False,
                        target_device=target_device
                    )
    
                    # Encode entities
                    # (CHUNK_SIZE, hidden_dim)
                    embeddings: torch.Tensor | np.ndarray = model.encode_entities(**model_input_e)
                    embeddings = embeddings.cpu().numpy()
                    # print(target_device, chunk_id, len(passages), embeddings.shape)

                results_queue.put([chunk_id, embeddings])

            except queue.Empty:
                break
 

class BlinkBiEncoderPreprocessor:

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_seg_len: int,
        entity_seq_length: int
    ) -> None:
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.max_seg_len: int = max_seg_len
        self.entity_seq_length: int = entity_seq_length

        self.cls_token: str = tokenizer.cls_token
        self.sep_token: str = tokenizer.sep_token

    def preprocess_entities(self, candidate_entity_passages: list[EntityPassage]) -> dict[str, Any]:
        preprocessed_data: dict[str, Any] = OrderedDict()

        #####
        # texts: list[list[str]]
        #   (n_candidates,)
        #####

        # (n_candidates,)
        texts: list[list[str]] = [
            (p["title"] + " : " + p["text"]).split()
            for p in candidate_entity_passages
        ]
        preprocessed_data["texts"] = texts

        #####
        # bert_input: dict[str, Any]
        # segments: list[list[str]]
        # segments_id: list[list[int]]
        # segments_mask: list[list[int]]
        #####
        inputs: BatchEncoding = self.tokenizer(
            [" ".join(t) for t in texts],
            # max_length=self.max_seg_len,
            max_length=self.entity_seq_length,
            padding=True,
            truncation=True,
            return_overflowing_tokens=False
        )
        bert_input: dict[str, Any] = {}
        bert_input["segments_id"] = inputs["input_ids"]
        bert_input["segments"] = [
            self.tokenizer.convert_ids_to_tokens(seg)
            for seg in inputs["input_ids"]
        ]
        bert_input["segments_mask"] = inputs["attention_mask"]
        preprocessed_data["bert_input"] = bert_input

        return preprocessed_data

    def preprocess_mentions(self, document: Document) -> dict[str, Any]:
        preprocessed_data: dict[str, Any] = OrderedDict()

        #####
        # doc_key: str
        # sentences: list[list[str]]
        # mentions: list[MentionTuple]
        # entities: list[EntityTuple]
        #####

        preprocessed_data["doc_key"] = document["doc_key"]

        sentences: list[list[str]] = [s.split() for s in document["sentences"]]
        preprocessed_data["sentences"] = sentences

        if "entity_id" in document["mentions"][0]:
            with_supervision: bool = True
        else:
            with_supervision = False
        if with_supervision:
            mentions: list[MentionTuple] = [
                MentionTuple(
                    tuple(m["span"]),
                    m["name"],
                    m["entity_type"],
                    m["entity_id"]
                )
                for m in document["mentions"]
            ]
        else:
            mentions = [
                MentionTuple(
                    tuple(m["span"]),
                    m["name"],
                    m["entity_type"],
                    None
                )
                for m in document["mentions"]
            ]
        preprocessed_data["mentions"] = mentions

        if with_supervision:
            entities: list[EntityTuple] = [
                EntityTuple(
                    e["mention_indices"],
                    e["entity_type"],
                    e["entity_id"]
                )
                for e in document["entities"]
            ]
            preprocessed_data["entities"] = entities

        #####
        # mention_index_to_sentence_index: list[int]
        # sentence_index_to_mention_indices: list[list[int]]
        # mention_index_to_entity_index: list[int | None]
        #####

        # Mention index to sentence index
        token_index_to_sent_index: list[int] = [] # list[int]
        for sent_i, sent in enumerate(sentences):
            token_index_to_sent_index.extend([sent_i for _ in range(len(sent))])
        mention_index_to_sentence_index: list[int] = [] # list[int]
        for mention in mentions:
            begin_token_index: int
            end_token_index: int
            (begin_token_index, end_token_index) = mention.span
            sentence_index: int = token_index_to_sent_index[begin_token_index]
            assert token_index_to_sent_index[end_token_index] == sentence_index
            mention_index_to_sentence_index.append(sentence_index)
        preprocessed_data["mention_index_to_sentence_index"] \
            = mention_index_to_sentence_index

        # Sentence index to mention indices
        sentence_index_to_mention_indices: list[list[int] | None] = [None] * len(sentences)
        for mention_i, sent_i in enumerate(mention_index_to_sentence_index):
            if sentence_index_to_mention_indices[sent_i] is None:
                sentence_index_to_mention_indices[sent_i] = [mention_i]
            else:
                sentence_index_to_mention_indices[sent_i].append(mention_i)
        for sent_i in range(len(sentences)):
            if sentence_index_to_mention_indices[sent_i] is None:
                sentence_index_to_mention_indices[sent_i] = []
        preprocessed_data["sentence_index_to_mention_indices"] \
            = sentence_index_to_mention_indices

        if with_supervision:
            # Mention index to entity index
            # NOTE: Although a single mention may belong to multiple entities,
            #       we assign only one entity index to each mention
            mention_index_to_entity_index: list[int | None] = [None] * len(mentions)
            for entity_i, entity in enumerate(entities):
                for mention_i in entity.mention_indices:
                    mention_index_to_entity_index[mention_i] = entity_i
            preprocessed_data["mention_index_to_entity_index"] \
                = mention_index_to_entity_index

        #####
        # bert_input: dict[str, Any]
        # segments: list[list[str]]
        # segments_id: list[list[int]]
        # segments_mask: list[list[int]]
        # subtoken_index_to_word_index: list[int]
        # word_index_to_subtoken_indices: defaultdict[int, list[int]]
        # subtoken_index_to_sentence_index: list[int]
        # mention_begin_token_indices: list[int]
        # mention_end_token_indices: list[int]
        #####

        segments: list[list[str]]
        segments_id: list[list[int]]
        segments_mask: list[list[int]]
        subtoken_index_to_word_index: list[int]
        word_index_to_subtoken_indices: defaultdict[int, list[int]]
        subtoken_index_to_sentence_index: list[int]
        mention_begin_token_indices: list[int]
        mention_end_token_indices: list[int]
        (
            segments,
            segments_id,
            segments_mask,
            subtoken_index_to_word_index,
            word_index_to_subtoken_indices,
            subtoken_index_to_sentence_index,
            mention_begin_token_indices,
            mention_end_token_indices
        ) = self.tokenize_and_split(
            sentences=sentences,
            mentions=mentions
        )
        bert_input: dict[str, Any] = {}
        bert_input["segments"] = segments
        bert_input["segments_id"] = segments_id
        bert_input["segments_mask"] = segments_mask
        bert_input["subtoken_index_to_word_index"] \
            = subtoken_index_to_word_index
        bert_input["word_index_to_subtoken_indices"] \
            = word_index_to_subtoken_indices
        bert_input["subtoken_index_to_sentence_index"] \
            = subtoken_index_to_sentence_index
        preprocessed_data["bert_input"] = bert_input

        preprocessed_data["mention_begin_token_indices"] = mention_begin_token_indices
        preprocessed_data["mention_end_token_indices"] = mention_end_token_indices

        #####
        # mention_gold_entity_ids: list[str]
        #   (n_mentions,)
        # mention_gold_candidate_entity_indices: list[int]
        #   (n_mention,)
        #####

        # if with_supervision:
        #     # Candidate entities should be determined beforehand for each document
        #     # list[str]; (n_candidates,)
        #     candidate_entity_ids = [
        #         p["entity_id"] for p in candidate_entity_passages
        #     ]
        #     preprocessed_data["candidate_entity_ids"] = candidate_entity_ids

        #     # list[str]; (n_mentions,)
        #     mention_gold_entity_ids = [
        #         mention.entity_id for mention in mentions
        #     ]
        #     preprocessed_data["mention_gold_entity_ids"] = mention_gold_entity_ids

        #     # (n_mentions, n_candidates)
        #     matched = (
        #         np.asarray(mention_gold_entity_ids)[:,None]
        #         == np.asarray(candidate_entity_ids)
        #     )
        #     n_mentions = len(mention_gold_entity_ids)
        #     assert matched.sum() == n_mentions
        #     # list[int]; (n_mentions,)
        #     mention_gold_candidate_entity_indices = np.where(matched)[1].tolist()
        #     preprocessed_data["mention_gold_candidate_entity_indices"] \
        #         = mention_gold_candidate_entity_indices

        return preprocessed_data

    def preprocess_for_scoring(
        self,
        mentions: list[Mention],
        candidate_entity_passages: list[EntityPassage]
    ) -> dict[str, Any]:
        preprocessed_data: dict[str, Any] = OrderedDict()

        #####
        # mention_gold_entity_ids: list[str]
        #   (n_mentions,)
        # mention_gold_candidate_entity_indices: list[int]
        #   (n_mention,)
        #####

        # Candidate entities should be determined beforehand for each document
        # list[str]; (n_candidates,)
        candidate_entity_ids: list[str] = [
            p["entity_id"] for p in candidate_entity_passages
        ]
        preprocessed_data["candidate_entity_ids"] = candidate_entity_ids

        # list[str]; (n_mentions,)
        mention_gold_entity_ids: list[str] = [
            # mention.entity_id for mention in mentions
            mention["entity_id"] for mention in mentions
        ]
        preprocessed_data["mention_gold_entity_ids"] = mention_gold_entity_ids

        # (n_mentions, n_candidates)
        matched: np.ndarray = (
            np.asarray(mention_gold_entity_ids)[:,None]
            == np.asarray(candidate_entity_ids)
        )
        n_mentions: int = len(mention_gold_entity_ids)
        assert matched.sum() == n_mentions
        # list[int]; (n_mentions,)
        mention_gold_candidate_entity_indices: list[int] = np.where(matched)[1].tolist()
        preprocessed_data["mention_gold_candidate_entity_indices"] \
            = mention_gold_candidate_entity_indices

        return preprocessed_data

    #####
    # Subfunctions
    #####

    def tokenize_and_split(
        self,
        sentences: list[list[str]],
        mentions: list[MentionTuple]
    ) -> tuple[
        list[list[str]],
        list[list[int]],
        list[list[int]],
        list[int],
        defaultdict[int, list[int]],
        list[int],
        list[int],
        list[int]
    ]:
        # subtoken分割、subtoken単位でのtoken終点、文終点、メンション始点、
        #   メンション終点のindicatorsの作成
        sents_subtoken: list[list[str]]
        sents_token_end: list[list[bool]]
        sents_sentence_end: list[list[bool]]
        subtoken_index_to_word_index: list[int]
        sents_mention_begin: list[list[int]]
        sents_mention_end: list[list[int]]
        (
            sents_subtoken,
            sents_token_end,
            sents_sentence_end,
            subtoken_index_to_word_index,
            sents_mention_begin,
            sents_mention_end
        ) = self.tokenize(sentences=sentences, mentions=mentions)

        # 1階層のリストに変換
        doc_subtoken: list[str] = utils.flatten_lists(sents_subtoken) # list[str]
        doc_token_end: list[bool] = utils.flatten_lists(sents_token_end) # list[bool]
        doc_sentence_end: list[bool] = utils.flatten_lists(sents_sentence_end) # list[bool]
        doc_mention_begin: list[int] = utils.flatten_lists(sents_mention_begin)
        doc_mention_end: list[int] = utils.flatten_lists(sents_mention_end) # list[int]

        assert sum(doc_mention_begin) == sum(doc_mention_end)

        # BERTセグメントに分割
        segments: list[list[str]]
        word_index_to_subtoken_indices: defaultdict[int, list[int]]
        subtoken_index_to_sentence_index: list[int]
        mention_begin_token_indices: list[int]
        mention_end_token_indices: list[int]
        (
            segments,
            subtoken_index_to_word_index,
            word_index_to_subtoken_indices,
            subtoken_index_to_sentence_index,
            mention_begin_token_indices,
            mention_end_token_indices
        ) = self.split(
            doc_subtoken=doc_subtoken,
            doc_sentence_end=doc_sentence_end,
            doc_token_end=doc_token_end,
            subtoken_index_to_word_index=subtoken_index_to_word_index,
            doc_mention_begin=doc_mention_begin,
            doc_mention_end=doc_mention_end
        )

        assert (
            len(mention_begin_token_indices)
            == len(mention_end_token_indices)
            == len(mentions)
        )

        # subtoken IDへの変換とpaddingマスクの作成
        segments_id: list[list[int]]
        segments_mask: list[list[int]]
        segments_id, segments_mask = self.convert_to_token_ids_with_padding(
            segments=segments
        )

        return (
            segments,
            segments_id,
            segments_mask,
            subtoken_index_to_word_index,
            word_index_to_subtoken_indices,
            subtoken_index_to_sentence_index,
            mention_begin_token_indices,
            mention_end_token_indices
        )

    def tokenize(
        self,
        sentences: list[list[str]],
        mentions: list[MentionTuple]
    ) -> tuple[
        list[list[str]],
        list[list[bool]],
        list[list[bool]],
        list[int],
        list[list[int]],
        list[list[int]]
    ]:
        sents_subtoken: list[list[str]] = [] # list[list[str]]
        sents_token_end: list[list[bool]] = [] # list[list[bool]]
        sents_sentence_end: list[list[bool]] = [] # list[list[bool]]
        subtoken_index_to_word_index: list[int] = [] # list[int]

        sents_mention_begin: list[list[int]] = [] # list[list[int]]
        sents_mention_end: list[list[int]] = [] # list[list[int]]

        original_mention_begin_token_indices: np.ndarray = np.asarray(
            [m.span[0] for m in mentions] + [-1]
        )
        original_mention_end_token_indices: np.ndarray = np.asarray(
            [m.span[1] for m in mentions] + [-1]
        )

        word_idx: int = -1
        offset: int = 0
        for sent in sentences:
            sent_subtoken: list[str] = [] # list[str]
            sent_token_end: list[bool] = [] # list[bool]
            sent_sentence_end: list[bool] = [] # list[bool]
            sent_mention_begin: list[int] = [] # list[int]
            sent_mention_end: list[int] = [] # list[int]
            for token_i, token in enumerate(sent):
                word_idx += 1
                # サブトークン
                subtokens: list[str] = self.tokenizer.tokenize(token)
                if len(subtokens) == 0:
                    subtokens = [self.tokenizer.unk_token]
                sent_subtoken.extend(subtokens)
                # トークンの終了位置
                sent_token_end += [False] * (len(subtokens) - 1) + [True]
                # 文の終了位置 (仮)
                sent_sentence_end += [False] * len(subtokens)
                # subtoken index -> word index
                subtoken_index_to_word_index += [word_idx] * len(subtokens)
                # メンションの開始位置、終了位置
                begin_count: int = len(np.where(
                    original_mention_begin_token_indices == (offset + token_i)
                )[0])
                end_count: int = len(np.where(
                    original_mention_end_token_indices == (offset + token_i)
                )[0])
                sent_mention_begin += [begin_count] + [0] * (len(subtokens) - 1)
                sent_mention_end += [end_count] + [0] * (len(subtokens) - 1)
            # 文の終了位置
            sent_sentence_end[-1] = True
            assert sum(sent_mention_begin) == sum(sent_mention_end)
            sents_subtoken.append(sent_subtoken)
            sents_token_end.append(sent_token_end)
            sents_sentence_end.append(sent_sentence_end)
            sents_mention_begin.append(sent_mention_begin)
            sents_mention_end.append(sent_mention_end)

            offset += len(sent)

        return (
            sents_subtoken,
            sents_token_end,
            sents_sentence_end,
            subtoken_index_to_word_index,
            sents_mention_begin,
            sents_mention_end
        )

    def split(
        self,
        doc_subtoken: list[str],
        doc_sentence_end: list[bool],
        doc_token_end: list[bool],
        subtoken_index_to_word_index: list[int],
        doc_mention_begin: list[int],
        doc_mention_end: list[int]
    ) -> tuple[
        list[list[str]],
        list[int],
        defaultdict[int, list[int]],
        list[int],
        list[int],
        list[int]
    ]:
        segments: list[list[str]] = [] # list[list[str]]
        segments_subtoken_map: list[list[int]] = [] # list[list[int]]
        segments_mention_begin: list[list[int]] = [] # list[list[int]]
        segments_mention_end: list[list[int]] = [] # list[list[int]]

        n_subtokens: int = len(doc_subtoken)
        curr_idx: int = 0 # Index for subtokens
        while curr_idx < len(doc_subtoken):
            # Try to split at a sentence end point
            end_idx: int = min(curr_idx + self.max_seg_len - 1 - 2, n_subtokens - 1)
            while end_idx >= curr_idx and not doc_sentence_end[end_idx]:
                end_idx -= 1
            if end_idx < curr_idx:
                logger.warning("No sentence end found; split at token end")
                # If no sentence end point found, try to split at token end point
                end_idx = min(
                    curr_idx + self.max_seg_len - 1 - 2,
                    n_subtokens - 1
                )
                seg_before: str = \
                    "\"" + " ".join(doc_subtoken[curr_idx:end_idx+1]) + "\""
                while end_idx >= curr_idx and not doc_token_end[end_idx]:
                    end_idx -= 1
                if end_idx < curr_idx:
                    logger.warning("Cannot split valid segment: no sentence end or token end")
                    raise Exception
                seg_after: str \
                    = "\"" + " ".join(doc_subtoken[curr_idx:end_idx+1]) + "\""
                logger.warning("------")
                logger.warning("Segment where no sentence-ending position was found:")
                logger.warning(seg_before)
                logger.warning("---")
                logger.warning("Segment splitted based on a token-ending position:")
                logger.warning(seg_after)
                logger.warning("------")

            segment: list[str] = doc_subtoken[curr_idx: end_idx + 1]
            segment_subtoken_map: list[int] = \
                subtoken_index_to_word_index[curr_idx: end_idx + 1]
            segment_mention_begin: list[int] = doc_mention_begin[curr_idx: end_idx + 1]
            segment_mention_end: list[int] = doc_mention_end[curr_idx: end_idx + 1]
            segment = [self.cls_token] + segment + [self.sep_token]
            # NOTE: [CLS] is treated as the first subtoken
            #       of the first word for each segment
            # NOTE: [SEP] is treated as the last subtoken
            #       of the last word for each segment
            segment_subtoken_map = (
                [segment_subtoken_map[0]]
                + segment_subtoken_map
                + [segment_subtoken_map[-1]]
            )
            # segment_mention_begin = [False] + segment_mention_begin + [False]
            # segment_mention_end = [False] + segment_mention_end + [False]
            segment_mention_begin = [0] + segment_mention_begin + [0]
            segment_mention_end = [0] + segment_mention_end + [0]

            segments.append(segment)
            segments_subtoken_map.append(segment_subtoken_map)
            segments_mention_begin.append(segment_mention_begin)
            segments_mention_end.append(segment_mention_end)

            curr_idx = end_idx + 1

        # Create a map from word index to subtoken indices (list)
        word_index_to_subtoken_indices: defaultdict[int, list[int]] \
            = self.get_word_index_to_subtoken_indices(
                segments_subtoken_map=segments_subtoken_map
            )

        # Subtoken index to word index
        subtoken_index_to_word_index = utils.flatten_lists(
            segments_subtoken_map
        )

        # Subtoken index to sentence index
        subtoken_index_to_sentence_index: list[int] \
            = self.get_subtoken_index_to_sentence_index(
                segments=segments,
                doc_sentence_end=doc_sentence_end
            )

        # Subtoken indices for mention spans
        mention_begin_token_indices: list[int] = utils.flatten_lists(
            [
                [subtok_i] * cnt
                for subtok_i, cnt in enumerate(
                    utils.flatten_lists(segments_mention_begin)
                )
            ]
        )
        mention_end_token_indices: list[int] = utils.flatten_lists(
            [
                [subtok_i] * cnt
                for subtok_i, cnt in enumerate(
                    utils.flatten_lists(segments_mention_end)
                )
            ]
        )

        return (
            segments,
            subtoken_index_to_word_index,
            word_index_to_subtoken_indices,
            subtoken_index_to_sentence_index,
            mention_begin_token_indices,
            mention_end_token_indices
        )

    def get_word_index_to_subtoken_indices(
        self,
        segments_subtoken_map: list[list[int]]
    ) -> defaultdict[int, list[int]]:
        word_index_to_subtoken_indices: defaultdict[int, list[int]] = defaultdict(list)
        offset: int = 0
        for segment_subtoken_map in segments_subtoken_map:
            for subtok_i, word_i in enumerate(segment_subtoken_map):
                if subtok_i == 0 or subtok_i == len(segment_subtoken_map) - 1:
                    continue
                word_index_to_subtoken_indices[word_i].append(offset + subtok_i)
            offset += len(segment_subtoken_map)
        return word_index_to_subtoken_indices

    def get_subtoken_index_to_sentence_index(
        self,
        segments: list[list[str]],
        doc_sentence_end: list[bool]
    ) -> list[int]:
        assert len(doc_sentence_end) == sum([len(seg) - 2 for seg in segments])
        sent_map: list[int] = []
        sent_idx: int
        subtok_idx: int
        sent_idx, subtok_idx = 0, 0
        for segment in segments:
            sent_map.append(sent_idx) # [CLS]
            length: int = len(segment) - 2
            for i in range(length):
                sent_map.append(sent_idx)
                sent_idx += int(doc_sentence_end[subtok_idx]) # 0 or 1
                subtok_idx += 1
            # [SEP] is the current sentence's last token
            sent_map.append(sent_idx - 1)
        return sent_map

    def convert_to_token_ids_with_padding(
        self,
        segments: list[list[str]]
    ) -> tuple[list[list[int]], list[list[int]]]:
        segments_id: list[list[int]] = [] # list[list[int]]
        segments_mask: list[list[int]] = [] # list[list[int]]
        n_subtokens: int = sum([len(s) for s in segments])
        for segment in segments:
            segment_id: list[int] = self.tokenizer.convert_tokens_to_ids(segment)
            segment_mask: list[int] = [1] * len(segment_id)
            while len(segment_id) < self.max_seg_len:
                segment_id.append(0)
                segment_mask.append(0)
            segments_id.append(segment_id)
            segments_mask.append(segment_mask)
        assert np.sum(np.asarray(segments_mask)) == n_subtokens
        return segments_id, segments_mask

