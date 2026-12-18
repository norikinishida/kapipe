from __future__ import annotations

from collections import OrderedDict
import copy
import logging
import os
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn import Parameter
from transformers import AutoModel
from transformers import AutoTokenizer
from transformers import PreTrainedModel, PreTrainedTokenizer, BatchEncoding
from transformers.modeling_outputs import ModelOutput
from tqdm import tqdm
import jsonlines

from .. import evaluation
from .. import utils
from ..datatypes import (
    Document,
    Mention,
    Entity,
    EntityPage,
    CandEntKeyInfo,
    CandidateEntitiesForDocument
)
from ..nn_utils import get_optimizer2, get_scheduler2
from ..resources import resolve_snapshot_path
from ..utils import BestScoreHolder
from .base import BaseEDReranker


logger: logging.Logger = logging.getLogger(__name__)


class BlinkCrossEncoder(BaseEDReranker):
    """
    A class for entity disambiguation (reranking) using the BLINK Cross-Encoder (Wu et al., 2020).
    """

    @classmethod
    def from_identifier(
        cls,
        identifier: str,
        device: str = "cuda",
    ) -> "BlinkCrossEncoder":

        # Resolve the public identifier to the corresponding local snapshot
        snapshot_path: str = resolve_snapshot_path(
            component_name="ed_reranking",
            method_name="blink_cross_encoder",
            identifier=identifier,
        )

        # Load the reranker from the resolved snapshot
        reranker: BlinkCrossEncoder = cls.from_snapshot(
            snapshot_path=snapshot_path,
            device=device,
        )

        # Store the public identifier for later inspection
        reranker.identifier = identifier

        return reranker

    @classmethod
    def from_snapshot(
        cls,
        snapshot_path: str,
        device: str = "cuda",
    ) -> "BlinkCrossEncoder":

        # Define the default paths for the resources in the snapshot
        model_path: str = snapshot_path + "/model.pt"
        component_config_path: str = snapshot_path + "/component_config.json"
        entity_dict_path: str = snapshot_path + "/entity_dict.json"

        # Load the component configuration
        component_config: dict[str, Any] = utils.read_json(component_config_path)
        logger.info(f"Loaded component configuration from {component_config_path}")
        logger.info(utils.pretty_format_dict(component_config))

        # Initialize the reranker from explicit snapshot resources
        reranker: BlinkCrossEncoder = cls(
            # Internal
            **component_config,
            entity_dict_path=entity_dict_path,
            # Optional
            device=device,
        )

        # Store the snapshot path for later inspection
        reranker.snapshot_path = snapshot_path

        # Load trained model parameters from the snapshot
        reranker.model.load_state_dict(
            torch.load(model_path, map_location=torch.device("cpu")),
            strict=False
        )
        logger.info(f"Loaded model parameters from {model_path}")

        # Move the model again after loading parameters
        reranker.model.to(reranker.model.device)

        return reranker

    def __init__(
        self,
        # Internal
        model_name: str,
        bert_pretrained_model_name_or_path: str,
        max_seg_len: int,
        mention_context_length: int,
        max_n_candidates_in_training: int,
        max_n_candidates_in_inference: int,
        entity_dict_path: str,
        # Optional
        device: str = "cuda",
        **unused_kwargs: object,
    ) -> None:
        logger.info("########## BlinkCrossEncoder Initialization Starts ##########")

        self.model_name: str = model_name
        self.bert_pretrained_model_name_or_path: str = bert_pretrained_model_name_or_path
        self.max_seg_len: int = max_seg_len
        self.mention_context_length: int = mention_context_length
        self.max_n_candidates_in_training: int = max_n_candidates_in_training
        self.max_n_candidates_in_inference: int = max_n_candidates_in_inference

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
        if self.model_name == "blink_cross_encoder_model":
            self.model: BlinkCrossEncoderModel = BlinkCrossEncoderModel(
                bert_pretrained_model_name_or_path=(
                    self.bert_pretrained_model_name_or_path
                ),
                max_seg_len=self.max_seg_len,
                entity_dict=self.entity_dict,
                mention_context_length=self.mention_context_length,
                device=device,
            )
        else:
            raise Exception(f"Invalid model_name: {self.model_name}")

        # Show parameter shapes
        # logger.info("Model parameters:")
        # for name, param in self.model.named_parameters():
        #     logger.infof"{name}: {tuple(param.shape)}")

        # Move the model to the specified device
        self.model.to(self.model.device)

        logger.info("########## BlinkCrossEncoder Initialization Ends ##########")

    def save(self, snapshot_path: str, model_only: bool = False) -> None:
        """Save the model, configuration, and entity dictionary to the specified snapshot path."""

        model_path: str = snapshot_path + "/model.pt"
        component_config_path: str = snapshot_path + "/component_config.json"
        entity_dict_path: str = snapshot_path + "/entity_dict.json"

        component_config: dict[str, Any] = {
            "model_name": self.model_name,
            "bert_pretrained_model_name_or_path": (
                self.bert_pretrained_model_name_or_path
            ),
            "max_seg_len": self.max_seg_len,
            "mention_context_length": self.mention_context_length,
            "max_n_candidates_in_training": self.max_n_candidates_in_training,
            "max_n_candidates_in_inference": self.max_n_candidates_in_inference,
        }

        torch.save(self.model.state_dict(), model_path)
        if not model_only:
            utils.write_json(component_config_path, component_config)
            utils.write_json(entity_dict_path, list(self.entity_dict.values()))

    def compute_loss(
        self,
        document: Document,
        candidate_entities_for_doc: CandidateEntitiesForDocument,
        mention_index: int
    ) -> tuple[torch.Tensor, float]:
        """Compute the loss for a single document and mention index."""

        # Ensure that the document and candidate entities correspond to the same example
        assert document["doc_key"] == candidate_entities_for_doc["doc_key"]

        # Switch to training mode
        self.model.train()

        # Preprocess the document and candidate entities for the specified mention index
        preprocessed_data: dict[str, Any] = self.model.preprocess(
            document=document,
            candidate_entities_for_doc=candidate_entities_for_doc,
            max_n_candidates=self.max_n_candidates_in_training,
        )

        # Tensorize the preprocessed data for the specified mention index
        model_input: dict[str, Any] = self.model.tensorize(
            preprocessed_data=preprocessed_data,
            mention_index=mention_index,
            compute_loss=True
        )

        # Forward pass through the model to compute the loss and accuracy
        model_output: ModelOutput = self.model.forward(**model_input)

        return (
            model_output.loss,
            model_output.acc
        )

    def rerank(
        self,
        document: Document,
        candidate_entities_for_doc: CandidateEntitiesForDocument
    ) -> Document:
        """Rerank candidate entities for a single document."""

        # Ensure that the document and candidate entities correspond to the same example
        assert document["doc_key"] == candidate_entities_for_doc["doc_key"]

        with torch.no_grad():
            # Switch to inference mode
            self.model.eval()

            # Return no entity if mention is missing
            if len(document["mentions"]) == 0:
                result_document: Document = copy.deepcopy(document)
                result_document["entities"] = []
                return result_document

            # Preprocess the document and candidate entities for inference
            preprocessed_data: dict[str, Any] = self.model.preprocess(
                document=document,
                candidate_entities_for_doc=candidate_entities_for_doc,
                max_n_candidates=self.max_n_candidates_in_inference,
            )

            # Rerank candidate entities for each mention in the document
            mentions: list[Mention] = []
            cands_for_mentions: list[list[CandEntKeyInfo]] = (
                candidate_entities_for_doc["candidate_entities"]
            )
            for mention_index in range(len(preprocessed_data["mentions"])):
                # Tensorize the preprocessed data for the current mention index
                model_input: dict[str, Any] = self.model.tensorize(
                    preprocessed_data=preprocessed_data,
                    mention_index=mention_index,
                    compute_loss=False
                )

                # Forward pass through the model to compute the logits
                model_output: ModelOutput = self.model.forward(**model_input)
                logits: torch.Tensor = model_output.logits # (1, n_candidates)

                # Determine the index of the predicted candidate entity with the
                # highest logit score.
                pred_candidate_entity_index: int = (
                    torch.argmax(logits, dim=1).cpu().item()
                )
                pred_candidate_entity_id: str = cands_for_mentions[mention_index][
                    pred_candidate_entity_index
                ]["entity_id"]
                mentions.append({"entity_id": pred_candidate_entity_id,})

            # Aggregate mentions based on the entity IDs
            entities: list[Entity] = utils.aggregate_mentions_to_entities(
                document=document,
                mentions=mentions
            )

            # Integrate the entities into the document
            result_document = copy.deepcopy(document)
            for m_i in range(len(result_document["mentions"])):
                result_document["mentions"][m_i].update(mentions[m_i])
            result_document["entities"] = entities

            return result_document


#####################
# Trainer (Evaluator), Model, Preprocessor
#####################


class BlinkCrossEncoderTrainer:
    """
    Trainer class for BLINK Cross-Encoder reranker.
    Handles training loop, evaluation, model saving, and early stopping.
    """

    def __init__(self, base_output_path: str) -> None:
        self.base_output_path: str = base_output_path
        self.paths: dict[str, str] = self.get_paths()

    def get_paths(self) -> dict[str, str]:
        paths: dict[str, str] = {}
        # configurations
        paths["snapshot_path"] = self.base_output_path
        # training outputs
        paths["train_losses_path"] = self.base_output_path + "/train.losses.jsonl"
        paths["dev_evals_path"] = self.base_output_path + "/dev.eval.jsonl"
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
        reranker: BlinkCrossEncoder,
        documents: list[Document],
        candidate_entities: list[CandidateEntitiesForDocument],
        split: str
    ) -> None:
        # Cache the gold annotations for evaluation
        gold_path: str = self.paths[f"{split}_gold_path"]
        if not os.path.exists(gold_path):
            kb_entity_ids: set[str] = set(list(reranker.entity_dict.keys()))
            gold_documents: list[Document] = []
            for document, candidate_entities_for_doc in tqdm(
                zip(documents, candidate_entities),
                desc="dataset setup"
            ):
                gold_doc: Document = copy.deepcopy(document)

                cands_for_mentions: list[list[CandEntKeyInfo]] = (
                    candidate_entities_for_doc["candidate_entities"]
                )
                mentions: list[Mention] = document["mentions"]
                assert len(mentions) == len(cands_for_mentions)

                for m_i, (mention, cands_for_mention) in enumerate(zip(
                    mentions,
                    cands_for_mentions
                )):
                    cand_entity_ids: list[str] = [c["entity_id"] for c in cands_for_mention]
                    entity_id: str = mention["entity_id"]
                    in_kb: bool = entity_id in kb_entity_ids
                    in_cand: bool = entity_id in cand_entity_ids
                    gold_doc["mentions"][m_i]["in_kb"] = in_kb
                    gold_doc["mentions"][m_i]["in_cand"] = in_cand
                gold_documents.append(gold_doc)
            utils.write_json(gold_path, gold_documents)
            logger.info(f"Saved the gold annotations for evaluation in {gold_path}")

    def train(
        self,
        reranker: BlinkCrossEncoder,
        train_documents: list[Document],
        train_candidate_entities: list[CandidateEntitiesForDocument],
        dev_documents: list[Document],
        dev_candidate_entities: list[CandidateEntitiesForDocument],
        #
        max_training_instances: int | None,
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

        # Collect tuples of (document index, mention index, gold entity rank in candidates)
        train_doc_index_and_mention_index_tuples: list[tuple[np.integer, int, float]] | np.ndarray = [] # list[tuple[np.integer, int, float]]
        train_doc_indices: np.ndarray = np.arange(len(train_documents))
        for doc_i in train_doc_indices:
            ranks: list[float] = train_candidate_entities[doc_i][
                "original_gold_entity_rank_list"
            ]
            for m_i in range(len(train_documents[doc_i]["mentions"])):
                rank: float = ranks[m_i]
                train_doc_index_and_mention_index_tuples.append((doc_i, m_i, rank))

        # Sort the tuples based on their ranks in descending order
        train_doc_index_and_mention_index_tuples = sorted(
            train_doc_index_and_mention_index_tuples,
            key=lambda tpl: -tpl[-1]
        )
        train_doc_index_and_mention_index_tuples = np.asarray(
            train_doc_index_and_mention_index_tuples
        )

        # Limit the training instances to MAX_TRAINING_INSTANCES
        if max_training_instances is not None:
            n_prev_instances: int = len(train_doc_index_and_mention_index_tuples)
            train_doc_index_and_mention_index_tuples = (
                train_doc_index_and_mention_index_tuples[
                    :max_training_instances
                ]
            )
            n_new_instances: int = len(train_doc_index_and_mention_index_tuples)
            if n_prev_instances != n_new_instances:
                logger.info("Removed training mentions where the gold entity appears at a lower rank among the candidates")
                logger.info(f"{n_prev_instances} -> {n_new_instances} mentions")

        n_train: int = len(train_doc_index_and_mention_index_tuples)
        total_update_steps: int = n_train * max_epoch // (batch_size * gradient_accumulation_steps)
        warmup_steps: int = int(total_update_steps * warmup_ratio)

        logger.info("Number of training mentions: %d" % n_train)
        logger.info("Number of epochs: %d" % max_epoch)
        logger.info("Batch size: %d" % batch_size)
        logger.info("Gradient accumulation steps: %d" % gradient_accumulation_steps)
        logger.info("Total update steps: %d" % total_update_steps)
        logger.info("Warmup steps: %d" % warmup_steps)

        optimizer: torch.optim.Optimizer = get_optimizer2(
            model=reranker.model,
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

        # Evaluate the reranker
        scores: dict[str, Any] | None = self.evaluate(
            reranker=reranker,
            documents=dev_documents,
            candidate_entities=dev_candidate_entities,
            split="dev",
            #
            get_scores_only=True
        )
        scores.update({"epoch": 0, "step": 0})
        writer_dev.write(scores)
        logger.info(utils.pretty_format_dict(scores))

        # Set the best validation score
        bestscore_holder.compare_scores(
            scores["inkb_normalized_accuracy"]["accuracy"],
            0
        )

        # Save
        reranker.save(snapshot_path=self.paths["snapshot_path"])
        logger.info(f"Saved config, entity dictionary, and model to {self.paths['snapshot_path']}")

        ##################
        # Training Loop
        ##################

        bert_param: list[Parameter]
        task_param: list[Parameter]
        bert_param, task_param = reranker.model.get_params()
        reranker.model.zero_grad()
        step: int = 0
        batch_i: int = 0

        # Variables for reporting
        loss_accum: float = 0.0
        acc_accum: float = 0.0
        accum_count: int = 0

        progress_bar: tqdm = tqdm(total=total_update_steps, desc="training steps")

        for epoch in range(1, max_epoch + 1):

            perm: np.ndarray = np.random.permutation(n_train)

            for instance_i in range(0, n_train, batch_size):

                ##################
                # Forward
                ##################

                batch_i += 1

                # Initialize loss
                batch_loss: float | torch.Tensor = 0.0
                batch_acc: float = 0.0
                actual_batchsize: int | float = 0

                for (doc_i, mention_index, _) in (
                    train_doc_index_and_mention_index_tuples[
                        perm[instance_i : instance_i + batch_size]
                    ]
                ):
                    doc_i: int = int(doc_i)
                    mention_index: int = int(mention_index)

                    # Forward and compute loss
                    one_loss: torch.Tensor
                    one_acc: float
                    one_loss, one_acc = reranker.compute_loss(
                        document=train_documents[doc_i],
                        candidate_entities_for_doc=train_candidate_entities[doc_i],
                        mention_index=mention_index
                    )

                    # Accumulate the loss
                    batch_loss = batch_loss + one_loss
                    batch_acc = batch_acc + one_acc
                    actual_batchsize += 1

                # Average the loss
                actual_batchsize = float(actual_batchsize)
                batch_loss = batch_loss / actual_batchsize # loss per mention
                batch_acc = batch_acc / actual_batchsize # accuracy per mention

                ##################
                # Backward
                ##################

                batch_loss = batch_loss / gradient_accumulation_steps
                batch_loss.backward()

                # Accumulate for reporting
                loss_accum += float(batch_loss.cpu())
                acc_accum += batch_acc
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

                    reranker.model.zero_grad()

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
                        "accuracy": 100.0 * acc_accum / accum_count,
                        "max_valid_inkb_acc": bestscore_holder.best_score,
                        "patience": bestscore_holder.patience
                    }
                    writer_train.write(report)
                    logger.info(utils.pretty_format_dict(report))
                    loss_accum = 0.0
                    acc_accum = 0.0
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

                    # Evaluate the reranker
                    scores = self.evaluate(
                        reranker=reranker,
                        documents=dev_documents,
                        candidate_entities=dev_candidate_entities,
                        split="dev",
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
                    logger.info("[Step %d] Max validation InKB normalized accuracy: %f" % (step, bestscore_holder.best_score))

                    # Save the model
                    if did_update:
                        reranker.save(
                            snapshot_path=self.paths["snapshot_path"],
                            model_only=True
                        )
                        logger.info(f"Saved model to {self.paths['snapshot_path']}")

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

    def evaluate(
        self,
        reranker: BlinkCrossEncoder,
        documents: list[Document],
        candidate_entities: list[CandidateEntitiesForDocument],
        split: str,
        #
        prediction_only: bool = False,
        get_scores_only: bool = False,
    ) -> dict[str, Any] | None:
        # Apply the reranker
        result_documents: list[Document] = []
        for document, candidate_entities_for_doc in tqdm(
            zip(documents, candidate_entities),
            total=len(documents),
            desc="reranking steps"
        ):
            result_document: Document = reranker.rerank(
                document=document,
                candidate_entities_for_doc=candidate_entities_for_doc
            )
            result_documents.append(result_document)

        # Save the prediction results
        utils.write_json(self.paths[f"{split}_pred_path"], result_documents)

        if prediction_only:
            return

        # Calculate the evaluation scores
        scores: dict[str, Any] = evaluation.ed.accuracy(
            pred_path=self.paths[f"{split}_pred_path"],
            gold_path=self.paths[f"{split}_gold_path"],
            inkb=True
        )
        scores.update(evaluation.ed.fscore(
            pred_path=self.paths[f"{split}_pred_path"],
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


class BlinkCrossEncoderModel(nn.Module):

    def __init__(
        self,
        bert_pretrained_model_name_or_path: str,
        max_seg_len: int,
        entity_dict: dict[str, EntityPage],
        mention_context_length: int,
        device: str = "cuda",
    ) -> None:
        super().__init__()

        ########################
        # Hyper parameters
        ########################

        self.bert_pretrained_model_name_or_path: str = bert_pretrained_model_name_or_path
        self.max_seg_len: int = max_seg_len
        self.entity_dict: dict[str, EntityPage] = entity_dict
        self.mention_context_length: int = mention_context_length
        self.device: str = device

        ########################
        # Components
        ########################

        # BERT, tokenizer
        self.bert: PreTrainedModel
        self.tokenizer: PreTrainedTokenizer
        self.bert, self.tokenizer = self._initialize_bert_and_tokenizer(
            pretrained_model_name_or_path=self.bert_pretrained_model_name_or_path
        )

        # Dimensionality
        self.hidden_dim: int = self.bert.config.hidden_size

        self.linear: nn.Linear = nn.Linear(self.hidden_dim, 1)

        ######
        # Preprocessor
        ######

        self.preprocessor: BlinkCrossEncoderPreprocessor = BlinkCrossEncoderPreprocessor(
            tokenizer=self.tokenizer,
            max_seg_len=self.max_seg_len,
            entity_dict=self.entity_dict,
            mention_context_length=self.mention_context_length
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
    # Forward pass
    ################

    def preprocess(
        self,
        document: Document,
        candidate_entities_for_doc: CandidateEntitiesForDocument,
        max_n_candidates: int | None = None
    ) -> dict[str, Any]:
        return self.preprocessor.preprocess(
            document=document,
            candidate_entities_for_doc=candidate_entities_for_doc,
            max_n_candidates=max_n_candidates
        )

    def tensorize(self, preprocessed_data: dict[str, Any], mention_index: int, compute_loss: bool) -> dict[str, Any]:
        model_input: dict[str, Any] = {}

        model_input["compute_loss"] = compute_loss

        # (n_candidates, max_seg_len)
        model_input["segments_id"] = torch.tensor(
            preprocessed_data["mention_index_to_bert_input"][mention_index]
            ["segments_id"],
            device=self.device
        )

        # (n_candidates, max_seg_len)
        model_input["segments_mask"] = torch.tensor(
            preprocessed_data["mention_index_to_bert_input"][mention_index]
            ["segments_mask"],
            device=self.device
        )

        # (n_candidates, max_seg_len)
        model_input["segments_token_type_id"] = torch.tensor(
            preprocessed_data["mention_index_to_bert_input"][mention_index]
            ["segments_token_type_id"],
            device=self.device
        )

        if not compute_loss:
            return model_input

        # For the training set, we assume that the first candidate
        #   is always the gold entity for the corresponding mention.
        # (1,)
        model_input["gold_candidate_entity_indices"] = torch.tensor(
            [0],
            device=self.device
        ).to(torch.long)

        return model_input

    def forward(
        self,
        segments_id: torch.Tensor,
        segments_mask: torch.Tensor,
        segments_token_type_id: torch.Tensor,
        compute_loss: bool,
        gold_candidate_entity_indices: torch.Tensor | None = None
    ) -> ModelOutput:
        """
        Shapes
        ----------
        segments_id : (n_candidates, max_seg_len)
        segments_mask : (n_candidates, max_seg_len)
        segments_token_type_id : (n_candidates, max_seg_len)
        gold_candidate_entity_indices : (1,)
        """
        # Encode tokens by BERT
        # (n_candidates, max_seg_len, hidden_dim)
        segments_vec: torch.Tensor = self.encode_tokens(
            segments_id=segments_id,
            segments_mask=segments_mask,
            segments_token_type_id=segments_token_type_id
        )

        # Get [CLS] vectors
        # (n_candidates, hidden_dim)
        candidate_entity_vectors: torch.Tensor = segments_vec[:, 0, :]

        # Compute logits by a linear layer
        # (n_candidates, 1)
        logits: torch.Tensor = self.linear(candidate_entity_vectors)
        # (1, n_candidates)
        logits = logits.unsqueeze(0).squeeze(-1)

        if not compute_loss:
            return ModelOutput(
                logits=logits
            )

        # Compute loss (summed over mentions)
        # (1,)
        loss: torch.Tensor = self.loss_function(logits, gold_candidate_entity_indices)
        loss = loss.sum() # Scalar

        # Compute accuracy
        # (1,)
        pred_candidate_entity_indices: torch.Tensor = torch.argmax(logits, dim=1)
        # (1,)
        acc: torch.Tensor | float = (
            pred_candidate_entity_indices == gold_candidate_entity_indices
        ).to(torch.float)
        acc = acc.sum().item() # Scalar

        return ModelOutput(
            logits=logits,
            loss=loss,
            acc=acc
        )

   ################
    # Subfunctions
    ################

    def encode_tokens(
        self,
        segments_id: torch.Tensor,
        segments_mask: torch.Tensor,
        segments_token_type_id: torch.Tensor
    ) -> torch.Tensor:
        """
        Shapes
        ----------
        segments_id : (n_candidates, max_seg_len)
        segments_mask : (n_candidates, max_seg_len)
        segments_token_type_id : (n_candidates, max_seg_len)
        Output : (n_candidates, max_seg_len, hidden_dim)
        """
        bert_output: ModelOutput = self.bert(
            input_ids=segments_id,
            attention_mask=segments_mask,
            token_type_ids=segments_token_type_id,
            output_attentions=False,
            output_hidden_states=False
        )
        # (n_candidates, max_seg_len, hidden_dim)
        segments_vec: torch.Tensor = bert_output["last_hidden_state"]
        return segments_vec


class BlinkCrossEncoderPreprocessor:

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_seg_len: int,
        entity_dict: dict[str, EntityPage],
        mention_context_length: int
    ) -> None:
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.max_seg_len: int = max_seg_len
        self.entity_dict: dict[str, EntityPage] = entity_dict
        self.mention_context_length: int = mention_context_length

        self.special_mention_begin_marker: str = "*"
        self.special_mention_end_marker: str = "*"
        self.special_entity_sep_marker: str = ":"

    def preprocess(
        self,
        document: Document,
        candidate_entities_for_doc: CandidateEntitiesForDocument,
        max_n_candidates: int | None = None
    ) -> dict[str, Any]:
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
        # mention_index_to_bert_input: list[dict[str, Any]]
        # segments: list[list[str]]
        # segments_id: list[list[int]]
        # segments_mask: list[list[int]]
        #####

        mention_index_to_bert_input: list[dict[str, Any]] = [] # list[dict[str, Any]]
        # list[list[CandEntKeyInfo]]
        cands_for_mentions: list[list[CandEntKeyInfo]] = candidate_entities_for_doc["candidate_entities"]
        for mention_index in range(len(document["mentions"])):
            # list[CandEntKeyInfo]
            cands_for_mention: list[CandEntKeyInfo] = cands_for_mentions[mention_index]
            if max_n_candidates is not None:
                cands_for_mention = cands_for_mention[:max_n_candidates]
            segments: list[list[str]]
            segments_id: list[list[int]]
            segments_mask: list[list[int]]
            segments_token_type_id: list[list[int]]
            (
                segments,
                segments_id,
                segments_mask,
                segments_token_type_id
            ) = self.tokenize_and_split(
                sentences=sentences,
                mention=mentions[mention_index],
                candidate_entities_for_mention=cands_for_mention
            )
            bert_input: dict[str, Any] = {}
            bert_input["segments"] = segments
            bert_input["segments_id"] = segments_id
            bert_input["segments_mask"] = segments_mask
            bert_input["segments_token_type_id"] = segments_token_type_id
            mention_index_to_bert_input.append(bert_input)
        preprocessed_data["mention_index_to_bert_input"] \
            = mention_index_to_bert_input

        return preprocessed_data

    #####
    # Subfunctions
    #####

    def tokenize_and_split(
        self,
        sentences: list[list[str]],
        mention: MentionTuple,
        candidate_entities_for_mention: list[CandEntKeyInfo]
    ) -> tuple[
        list[list[str]],
        list[list[int]],
        list[list[int]],
        list[list[int]]
    ]:
        # Make mention-side sequence
        words: list[str] = utils.flatten_lists(sentences) # list[str]
        begin_i: int
        end_i: int
        begin_i, end_i = mention.span
        left_context: str = " ".join(
            words[begin_i - self.mention_context_length : begin_i]
        )
        mention_string: str = " ".join(
            words[begin_i : end_i + 1]
        )
        right_context: str = " ".join(
            words[end_i + 1 : end_i + 1 + self.mention_context_length]
        )
        # "<left context> * <mention> * <right context>"
        mention_seq: str = " ".join([
            left_context,
            self.special_mention_begin_marker,
            mention_string,
            self.special_mention_end_marker,
            right_context
        ])
        # Make entity-side sequence
        entity_seqs: list[str] = [] # list[str]
        for cand in candidate_entities_for_mention:
            entity_id: str = cand["entity_id"]
            epage: EntityPage = self.entity_dict[entity_id]
            canonical_name: str = epage["canonical_name"]
            # synonyms = epage["synonyms"]
            description: str = epage["description"]
            # "<canonical name> : <description>"
            entity_seq: str = " ".join([
                canonical_name,
                self.special_entity_sep_marker,
                description
            ])
            entity_seqs.append(entity_seq)
        # Combine and tokenize the sequences
        # [CLS] <left context> * <mention> * <right context> [SEP] <canonical name> : <description> [SEP]
        inputs: BatchEncoding = self.tokenizer(
            [mention_seq] * len(entity_seqs),
            entity_seqs,
            max_length=self.max_seg_len,
            padding=True,
            truncation="only_second",
            return_overflowing_tokens=False # NOTE
        )
        segments_id: list[list[int]] = inputs["input_ids"] # list[list[int]]
        segments: list[list[str]] = [
            self.tokenizer.convert_ids_to_tokens(seg)
            for seg in inputs["input_ids"]
        ] # list[list[str]]
        segments_mask: list[list[int]] = inputs["attention_mask"] # list[list[int]]
        segments_token_type_id: list[list[int]] = inputs["token_type_ids"] # list[list[int]]
        return (
            segments,
            segments_id,
            segments_mask,
            segments_token_type_id
        )

