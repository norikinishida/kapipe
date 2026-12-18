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
import torch.nn.functional as F
from transformers import AutoModel
from transformers import AutoTokenizer
from transformers import PreTrainedModel, PreTrainedTokenizer, BatchEncoding
from transformers.modeling_outputs import ModelOutput
from opt_einsum import contract
from tqdm import tqdm
import jsonlines


from .. import evaluation
from .. import utils
from ..datatypes import Document, Triple, EntityPage, Mention, Entity
from ..nn_utils import (
    AdaptiveThresholdingLoss,
    get_optimizer2,
    get_scheduler2
)
from ..resources import resolve_snapshot_path
from ..utils import BestScoreHolder
from .base import BaseDocRE


logger: logging.Logger = logging.getLogger(__name__)


class MAATLOP(BaseDocRE):
    """
    A class for performing document-level relation extraction using Mention-Agnostic ATLOP (Oumaima and Nishida et al., 2024)
    """

    @classmethod
    def from_identifier(
        cls,
        identifier: str,
        device: str = "cuda",
    ) -> "MAATLOP":

        # Resolve the public identifier to the corresponding local snapshot
        snapshot_path: str = resolve_snapshot_path(
            component_name="docre",
            method_name="ma_atlop",
            identifier=identifier,
        )

        # Load the extractor from the resolved snapshot
        extractor: MAATLOP = cls.from_snapshot(
            snapshot_path=snapshot_path,
            device=device,
        )

        # Store the public identifier for later inspection
        extractor.identifier = identifier

        return extractor

    @classmethod
    def from_snapshot(
        cls,
        snapshot_path: str,
        device: str = "cuda",
    ) -> "MAATLOP":

        # Define the default paths for the resources in the snapshot
        model_path: str = snapshot_path + "/model.pt"
        component_config_path: str = snapshot_path + "/component_config.json"
        vocab_path: str = snapshot_path + "/relations.vocab.txt"
        entity_dict_path: str = snapshot_path + "/entity_dict.json"

        # Load the component configuration
        component_config: dict[str, Any] = utils.read_json(component_config_path)
        logger.info(f"Loaded component configuration from {component_config_path}")
        logger.info(utils.pretty_format_dict(component_config))

        # Initialize the extractor from explicit snapshot resources
        extractor: MAATLOP = cls(
            # Internal
            **component_config,
            vocab_relation=vocab_path,
            entity_dict_path=entity_dict_path,
            # Optional
            device=device,
        )

        # Store the snapshot path for later inspection
        extractor.snapshot_path = snapshot_path

        # Load trained model parameters from the snapshot
        extractor.model.load_state_dict(
            torch.load(model_path, map_location=torch.device("cpu")),
            strict=False
        )
        logger.info(f"Loaded model parameters from {model_path}")

        # Move the model again after loading parameters
        extractor.model.to(extractor.model.device)

        return extractor

    def __init__(
        self,
        # Internal
        model_name: str,
        bert_pretrained_model_name_or_path: str,
        max_seg_len: int,
        entity_seq_length: int,
        bilinear_block_size: int,
        use_localized_context_pooling: bool,
        possible_head_entity_types: list[str] | None,
        possible_tail_entity_types: list[str] | None,
        top_k_labels: int,
        #
        use_mention_as_canonical_name: bool,
        do_negative_entity_sampling: bool,
        negative_entity_ratio: float | None,
        #
        vocab_relation: dict[str, int] | str,
        entity_dict_path: str,
        # Optional
        device: str = "cuda",
        **unused_kwargs: object,
    ) -> None:
        logger.info("########## MAATLOP Initialization Starts ##########")

        self.model_name: str = model_name
        self.bert_pretrained_model_name_or_path: str = bert_pretrained_model_name_or_path
        self.max_seg_len: int = max_seg_len
        self.entity_seq_length: int = entity_seq_length
        self.bilinear_block_size: int = bilinear_block_size
        self.use_localized_context_pooling: bool = use_localized_context_pooling
        self.possible_head_entity_types: list[str] | None = possible_head_entity_types
        self.possible_tail_entity_types: list[str] | None = possible_tail_entity_types
        self.top_k_labels: int = top_k_labels

        self.use_mention_as_canonical_name: bool = use_mention_as_canonical_name
        self.do_negative_entity_sampling: bool = do_negative_entity_sampling
        self.negative_entity_ratio: float | None = negative_entity_ratio

        # Load the relation vocabulary
        if isinstance(vocab_relation, str):
            vocab_path: str = vocab_relation
            vocab_relation = utils.read_vocab(vocab_path)
            logger.info(f"Loaded relation type vocabulary from {vocab_path}")
        self.vocab_relation: dict[str, int] = vocab_relation
        self.ivocab_relation: dict[int, str] = {
            relation_id: relation
            for relation, relation_id in self.vocab_relation.items()
        }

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

        # Store the knowledge-base entity identifiers
        self.kb_entity_ids: list[str] = list(self.entity_dict.keys())

        # Initialize the model
        if self.model_name == "ma_atlop_model":
            self.model: MAATLOPModel = MAATLOPModel(
                bert_pretrained_model_name_or_path=(
                    self.bert_pretrained_model_name_or_path
                ),
                max_seg_len=self.max_seg_len,
                entity_dict=self.entity_dict,
                entity_seq_length=self.entity_seq_length,
                use_localized_context_pooling=(
                    self.use_localized_context_pooling
                ),
                bilinear_block_size=self.bilinear_block_size,
                use_entity_loss=self.do_negative_entity_sampling,
                vocab_relation=self.vocab_relation,
                possible_head_entity_types=self.possible_head_entity_types,
                possible_tail_entity_types=self.possible_tail_entity_types,
                use_mention_as_canonical_name=(
                    self.use_mention_as_canonical_name
                ),
                device=device,
            )
        else:
            raise ValueError(f"Invalid model_name: {self.model_name}")

        # Show parameter shapes
        # logger.info("Model parameters:")
        # for name, param in self.model.named_parameters():
        #     logger.info(f"{name}: {tuple(param.shape)}")

        # Move the model to the specified device
        self.model.to(self.model.device)

        logger.info("########## MAATLOP Initialization Ends ##########")

    # def load_model(self, model_path: str) -> None:
    #     if ignored_names is None:
    #         self.model.load_state_dict(
    #             torch.load(path, map_location=torch.device("cpu")),
    #             strict=False
    #         )
    #     else:
    #         checkpoint = torch.load(path, map_location=torch.device("cpu"))
    #         for name in ignored_names:
    #             logger.info(f"Ignored {name} component in loading")
    #             checkpoint = {
    #                 k:v for k,v in checkpoint.items() if not name in k
    #             }
    #         self.model.load_state_dict(checkpoint, strict=False)

    def save(
        self,
        snapshot_path: str,
        model_only: bool = False
    ) -> None:
        """Save the model parameters, configuration, relation vocabulary, and entity dictionary."""

        model_path: str = snapshot_path + "/model.pt"
        component_config_path: str = snapshot_path + "/component_config.json"
        vocab_path: str = snapshot_path + "/relations.vocab.txt"
        entity_dict_path: str = snapshot_path + "/entity_dict.json"

        component_config: dict[str, Any] = {
            "model_name": self.model_name,
            "bert_pretrained_model_name_or_path": (
                self.bert_pretrained_model_name_or_path
            ),
            "max_seg_len": self.max_seg_len,
            "entity_seq_length": self.entity_seq_length,
            "bilinear_block_size": self.bilinear_block_size,
            "use_localized_context_pooling": self.use_localized_context_pooling,
            "possible_head_entity_types": self.possible_head_entity_types,
            "possible_tail_entity_types": self.possible_tail_entity_types,
            "top_k_labels": self.top_k_labels,
            "use_mention_as_canonical_name": self.use_mention_as_canonical_name,
            "do_negative_entity_sampling": self.do_negative_entity_sampling,
            "negative_entity_ratio": self.negative_entity_ratio,
        }
 
        torch.save(self.model.state_dict(), model_path)
        if not model_only:
            utils.write_json(component_config_path, component_config)
            utils.write_vocab(
                vocab_path,
                self.vocab_relation,
                write_frequency=False
            )
            utils.write_json(entity_dict_path, list(self.entity_dict.values()))

    def compute_loss(self, document: Document) -> (
        tuple[torch.Tensor, float, int, int, torch.Tensor, int]
        | tuple[torch.Tensor, float, int, int]
    ):
        # Switch to training mode
        self.model.train()

        # Perform negative entity sampling if enabled
        if self.do_negative_entity_sampling:
            document = self.sample_negative_entities_randomly(
                document=document,
                sample_size=round(
                    len(document["entities"]) * self.negative_entity_ratio
                )
            )

        # Preprocess the document
        preprocessed_data: dict[str, Any] = self.model.preprocess(document=document)

        # Tensorize the preprocessed data
        model_input: dict[str, Any] = self.model.tensorize(
            preprocessed_data=preprocessed_data,
            compute_loss=True
        )

        # Forward pass through the model
        model_output: ModelOutput = self.model.forward(**model_input)

        if self.do_negative_entity_sampling:
            return (
                model_output.pair_loss,
                model_output.pair_acc,
                model_output.n_valid_pairs,
                model_output.n_valid_triples,
                #
                model_output.entity_loss,
                model_output.n_entities,
            )
        else:
            return (
                model_output.pair_loss,
                model_output.pair_acc,
                model_output.n_valid_pairs,
                model_output.n_valid_triples
            )

    def sample_negative_entities_randomly(
        self,
        document: Document,
        sample_size: int
    ) -> Document:
        """Sample negative entities randomly from the knowledge base and integrate them into the document."""

        result_document: Document = copy.deepcopy(document)

        n_entities: int = len(result_document["entities"])

        gold_entity_ids: list[str] = [e["entity_id"] for e in result_document["entities"]]

        # Sample candidate entity ids from the entire KB
        sampled_entity_ids: np.ndarray | list[str] = np.random.choice(
            self.kb_entity_ids,
            sample_size + len(gold_entity_ids),
            replace=False
        )

        # Remove gold entities from the sampled list
        sampled_entity_ids = [
            eid
            for eid in sampled_entity_ids
            if eid not in gold_entity_ids
        ]
        sampled_entity_ids = sampled_entity_ids[:sample_size]

        # Retrieve the names and types for the sampled entity ids from the KB
        sampled_entity_names: list[str] = []
        sampled_entity_types: list[str] = []
        for eid in sampled_entity_ids:
            epage: EntityPage = self.entity_dict[eid]
            name: str = epage["canonical_name"]
            etype: str = epage["entity_type"]
            sampled_entity_names.append(name)
            sampled_entity_types.append(etype)

        # Integrate the sampled entities to the document
        sampled_entity_mention_index: list[int] = []
        for name, etype, eid in zip(
            sampled_entity_names,
            sampled_entity_types,
            sampled_entity_ids
        ):
            mention: Mention = {
                "span": None,
                "name": name,
                "entity_type": etype,
                "entity_id": eid,
            }
            result_document["mentions"].append(mention)
            sampled_entity_mention_index.append(len(result_document["mentions"]) - 1)

        # Mark all existing entities in the document as dummy entities
        for e_i in range(len(result_document["entities"])):
            result_document["entities"][e_i]["is_dummy"] = True

        # Integrate the sampled entities as new entities in the document
        for m_i, etype, eid in zip(
            sampled_entity_mention_index,
            sampled_entity_types,
            sampled_entity_ids
        ):
            entity: Entity = {
                "mention_indices": [m_i],
                "entity_type": etype,
                "entity_id": eid,
                "is_dummy": False,
            }
            result_document["entities"].append(entity)

        # Ensure that the number of entities in the result document is equal to the original number of entities plus the sample size
        assert len(result_document["entities"]) == (
            n_entities + sample_size
        )

        return result_document

    def extract(self, document: Document) -> Document:
        """Extract triples from a single document."""

        with torch.no_grad():
            # Switch to inference mode
            self.model.eval()

            # Preprocess the document
            preprocessed_data: dict[str, Any] = self.model.preprocess(document=document)

            # Return no triple if head or tail entity is missing
            if (
                len(preprocessed_data["pair_head_entity_indices"]) == 0
                or
                len(preprocessed_data["pair_tail_entity_indices"]) == 0
            ):
                result_document: Document = copy.deepcopy(document)
                result_document["relations"] = []
                return result_document

            # Tensorize the preprocessed data
            model_input: dict[str, Any] = self.model.tensorize(
                preprocessed_data=preprocessed_data,
                compute_loss=False
            )

            # Forward pass through the model
            model_output: ModelOutput = self.model.forward(**model_input)
            # (n_entity_pairs, n_relations)
            logits: torch.Tensor = model_output.pair_logits

            # Structurize the logits into triples
            triples: list[Triple] = self.structurize(
                pair_head_entity_indices=(
                    preprocessed_data["pair_head_entity_indices"]
                ),
                pair_tail_entity_indices=(
                    preprocessed_data["pair_tail_entity_indices"]
                ),
                logits=logits
            )

            # Integrate the triples into the document
            result_document = copy.deepcopy(document)
            result_document["relations"] = triples

            return result_document

    def structurize(
        self,
        pair_head_entity_indices: np.ndarray,
        pair_tail_entity_indices: np.ndarray,
        logits: torch.Tensor
    ) -> list[Triple]:
        """Structurize the logits into triples."""

        triples: list[Triple] = []

        # Get predicted relation labels (indices)
        # (n_entity_pairs, n_relations)
        pair_pred_relation_labels: np.ndarray = self.model.pair_loss_function.get_labels(
            logits=logits,
            top_k=self.top_k_labels
        ).cpu().numpy()

        for head_entity_i, tail_entity_i, rel_indicators in zip(
            pair_head_entity_indices,
            pair_tail_entity_indices,
            pair_pred_relation_labels
        ):
            # Skip self-relations
            if head_entity_i == tail_entity_i:
                continue

            # Find positive (i.e., non-zero) relation labels (indices)
            rel_indices: list[int] = np.nonzero(rel_indicators)[0].tolist()
            for rel_i in rel_indices:
                if rel_i != 0:
                    # Convert relation index to relation name
                    rel: str = self.ivocab_relation[rel_i]

                    # Add a new triple
                    triples.append({
                        "arg1": int(head_entity_i),
                        "relation": rel,
                        "arg2": int(tail_entity_i),
                        })

        return triples


#####################
# Trainer (Evaluator), Model, Preprocessor
#####################


class MAATLOPTrainer:
    """
    Trainer class for MA-ATLOP extractor.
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

        # required for Ign evaluation
        paths["gold_train_triples_path"] = self.base_output_path + "/gold_train_triples.json"

        return paths

    def setup_dataset(
        self,
        extractor: MAATLOP,
        documents: list[Document],
        split: str,
        with_gold_annotations: bool = True
    ) -> None:
        if split == "train":
            # Cache the gold training triples for Ign evaluation
            if not os.path.exists(self.paths["gold_train_triples_path"]):
                gold_train_triples: list[tuple[str, str, str]] = []
                for document in tqdm(documents, desc="dataset setup"):
                    mentions: list[Mention] = document["mentions"]
                    entity_index_to_mention_names: dict[int, list[str]] = {
                        e_i: [
                            mentions[m_i]["name"]
                            for m_i in e["mention_indices"]
                        ]
                        for e_i, e in enumerate(document["entities"])
                    }
                    for triple in document["relations"]:
                        arg1_entity_i: int = triple["arg1"]
                        rel: str = triple["relation"]
                        arg2_entity_i: int = triple["arg2"]
                        arg1_mention_names: list[str] = entity_index_to_mention_names[
                            arg1_entity_i
                        ]
                        arg2_mention_names: list[str] = entity_index_to_mention_names[
                            arg2_entity_i
                        ]
                        for arg1_mention_name in arg1_mention_names:
                            for arg2_mention_name in arg2_mention_names:
                                gold_train_triples.append((
                                    arg1_mention_name,
                                    rel,
                                    arg2_mention_name
                                ))
                gold_train_triples = list(set(gold_train_triples))
                gold_train_triples = {"root": gold_train_triples}
                utils.write_json(
                    self.paths["gold_train_triples_path"],
                    gold_train_triples
                )
                logger.info(f"Saved the gold training triples for Ign evaluation in {self.paths['gold_train_triples_path']}")

        # Cache the gold annotations for evaluation
        if split != "train" and with_gold_annotations:
            gold_path: str = self.paths[f"{split}_gold_path"]
            if not os.path.exists(gold_path):
                gold_documents: list[Document] = []
                for document in tqdm(documents, desc="dataset setup"):
                    gold_doc: Document = copy.deepcopy(document)
                    gold_documents.append(gold_doc)
                utils.write_json(gold_path, gold_documents)
                logger.info(f"Saved the gold annotations for evaluation in {gold_path}")

    def train(
        self,
        extractor: MAATLOP,
        train_documents: list[Document],
        dev_documents: list[Document],
        supplemental_info: dict[str, Any],
        #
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
        use_official_evaluation: bool = False,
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
            model=extractor.model,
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

        # Evaluate the extractor
        if use_official_evaluation:
            scores: dict[str, Any] | None = self.official_evaluate(
                extractor=extractor,
                documents=dev_documents,
                split="dev",
                supplemental_info=supplemental_info,
                #
                get_scores_only=True
            )
        else:
            scores = self.evaluate(
                extractor=extractor,
                documents=dev_documents,
                split="dev",
                supplemental_info=supplemental_info,
                #
                skip_intra_inter=True,
                skip_ign=True,
                get_scores_only=True
            )
        scores.update({"epoch": 0, "step": 0})
        writer_dev.write(scores)
        logger.info(utils.pretty_format_dict(scores))

        # Set the best validation score
        bestscore_holder.compare_scores(scores["standard"]["f1"], 0)

        # Save
        extractor.save(snapshot_path=self.paths["snapshot_path"])
        logger.info(f"Saved config, relation vocabulary, entity dictionary, and model to {self.paths['snapshot_path']}")

        ##################
        # Training Loop
        ##################

        bert_param: list[Parameter]
        task_param: list[Parameter]
        bert_param, task_param = extractor.model.get_params()
        extractor.model.zero_grad()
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
                batch_loss: float = 0.0
                batch_acc: float = 0.0
                actual_batchsize: int = 0
                actual_total_pairs: int = 0
                actual_total_triples: int = 0

                batch_entity_loss: float = 0.0
                actual_total_entities: int = 0

                for doc_i in train_doc_indices[
                    perm[instance_i : instance_i + batch_size]
                ]:

                    # Forward and compute loss
                    extractor_output: tuple[torch.Tensor, float, int, int, torch.Tensor, int] | tuple[torch.Tensor, float, int, int] = extractor.compute_loss(
                        document=train_documents[doc_i]
                    )
                    if extractor.do_negative_entity_sampling:
                        one_loss: torch.Tensor
                        one_acc: float
                        n_valid_pairs: int
                        n_valid_triples: int
                        one_entity_loss: torch.Tensor
                        n_entities: int
                        (
                            one_loss,
                            one_acc,
                            n_valid_pairs,
                            n_valid_triples,
                            one_entity_loss,
                            n_entities
                        ) = extractor_output
                    else:
                        (
                            one_loss,
                            one_acc,
                            n_valid_pairs,
                            n_valid_triples,
                        ) = extractor_output

                    # Accumulate the loss
                    batch_loss = batch_loss + one_loss
                    batch_acc += one_acc
                    actual_batchsize += 1
                    actual_total_pairs += n_valid_pairs
                    actual_total_triples += n_valid_triples
                    if extractor.do_negative_entity_sampling:
                        batch_entity_loss = batch_entity_loss + one_entity_loss
                        actual_total_entities += n_entities

                # Average the loss
                actual_batchsize = float(actual_batchsize)
                actual_total_pairs = float(actual_total_pairs)
                actual_total_triples = float(actual_total_triples)
                batch_loss = batch_loss / actual_total_pairs # loss per pair
                batch_acc = batch_acc / actual_total_triples
                if extractor.do_negative_entity_sampling:
                    actual_total_entities = float(actual_total_entities)
                    batch_entity_loss = batch_entity_loss / actual_total_entities # loss per entity

                ##################
                # Backward
                ##################

                batch_loss = batch_loss + batch_entity_loss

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

                    extractor.model.zero_grad()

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
                    # Rerpot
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
                        "max_valid_f1": bestscore_holder.best_score,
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

                    # Evaluate the extractor
                    if use_official_evaluation:
                        scores = self.official_evaluate(
                            extractor=extractor,
                            documents=dev_documents,
                            split="dev",
                            supplemental_info=supplemental_info,
                            #
                            get_scores_only=True
                        )
                    else:
                        scores = self.evaluate(
                            extractor=extractor,
                            documents=dev_documents,
                            split="dev",
                            supplemental_info=supplemental_info,
                            #
                            skip_intra_inter=True,
                            skip_ign=True,
                            get_scores_only=True
                        )
                    scores.update({"epoch": epoch, "step": step})
                    writer_dev.write(scores)
                    logger.info(utils.pretty_format_dict(scores))

                    # Update the best validation score
                    did_update: bool = bestscore_holder.compare_scores(
                        scores["standard"]["f1"],
                        epoch
                    )
                    logger.info("[Step %d] Max validation F1: %f" % (step, bestscore_holder.best_score))

                    # Save the model
                    if did_update:
                        extractor.save(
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
        extractor: MAATLOP,
        documents: list[Document],
        split: str,
        supplemental_info: dict[str, Any],
        #
        prediction_only: bool = False,
        skip_intra_inter: bool = False,
        skip_ign: bool = False,
        get_scores_only: bool = False
    ) -> dict[str, Any] | None:
        # Apply the extractor
        result_documents: list[Document] = []
        for document in tqdm(documents, desc="extraction steps"):
            result_document: Document = extractor.extract(document=document)
            result_documents.append(result_document)

        # Save the prediction results
        utils.write_json(self.paths[f"{split}_pred_path"], result_documents)
    
        if prediction_only:
            return

        # Calculate the evaluation scores
        scores: dict[str, Any] = evaluation.docre.fscore(
            pred_path=self.paths[f"{split}_pred_path"],
            gold_path=self.paths[f"{split}_gold_path"],
            skip_intra_inter=skip_intra_inter,
            skip_ign=skip_ign,
            # gold_documents_path=gold_documents_path,
            gold_train_triples_path=self.paths["gold_train_triples_path"]
        )

        if get_scores_only:
            return scores

        # Save the evalution scores
        utils.write_json(self.paths[f"{split}_eval_path"], scores)
        logger.info(utils.pretty_format_dict(scores))
        return scores

    def official_evaluate(
        self,
        extractor: MAATLOP,
        documents: list[Document],
        split: str,
        supplemental_info: dict[str, Any],
        #
        prediction_only: bool = False,
        get_scores_only: bool = False
    ) -> dict[str, Any] | None:
        # Apply the extractor
        result_documents: list[Document] = []
        for document in tqdm(documents, desc="extraction steps"):
            result_document: Document = extractor.extract(document=document)
            result_documents.append(result_document)

        # Save the prediction results
        utils.write_json(self.paths[f"{split}_pred_path"], result_documents)

        triples: list[dict[str, Any]] = evaluation.docre.to_official(
            input_path=self.paths[f"{split}_pred_path"],
            output_path=(
                self.paths[f"{split}_pred_path"].replace(".json", ".official.json")
            )
        )

        if prediction_only:
            return

        # Calculate the evaluation scores
        original_data_dir: str = supplemental_info["original_data_dir"]
        train_file_name: str = supplemental_info["train_file_name"]
        dev_file_name: str = supplemental_info[f"{split}_file_name"]
        scores: dict[str, Any] = evaluation.docre.official_evaluate(
            triples=triples,
            original_data_dir=original_data_dir,
            train_file_name=train_file_name,
            dev_file_name=dev_file_name
        )

        if get_scores_only:
            return scores

        # Save the evaluation scores
        utils.write_json(self.paths[f"{split}_eval_path"], scores)
        logger.info(utils.pretty_format_dict(scores))
        return scores


class MentionTuple(NamedTuple):
    span: tuple[int, int] | None
    name: str
    entity_type: str
    entity_id: str


class EntityTuple(NamedTuple):
    mention_indices: list[int]
    entity_type: str
    entity_id: str
    is_dummy: bool


class TripleTuple(NamedTuple):
    arg1: int
    relation: str
    arg2: int


class MAATLOPModel(nn.Module):

    def __init__(
        self,
        bert_pretrained_model_name_or_path: str,
        max_seg_len: int,
        entity_dict: dict[str, EntityPage],
        entity_seq_length: int,
        use_localized_context_pooling: bool,
        bilinear_block_size: int,
        use_entity_loss: bool,
        vocab_relation: dict[str, int],
        possible_head_entity_types: list[str] | None = None,
        possible_tail_entity_types: list[str] | None = None,
        use_mention_as_canonical_name: bool = False,
        device: str = "cuda",
    ) -> None:
        super().__init__()

        ########################
        # Hyper parameters
        ########################

        self.bert_pretrained_model_name_or_path: str = bert_pretrained_model_name_or_path
        self.max_seg_len: int = max_seg_len
        self.entity_dict: dict[str, EntityPage] = entity_dict
        self.entity_seq_length: int = entity_seq_length
        self.use_localized_context_pooling: bool = use_localized_context_pooling
        self.bilinear_block_size: int = bilinear_block_size
        self.use_entity_loss: bool = use_entity_loss
        self.vocab_relation: dict[str, int] = vocab_relation
        self.possible_head_entity_types: list[str] | None = possible_head_entity_types
        self.possible_tail_entity_types: list[str] | None = possible_tail_entity_types
        self.use_mention_as_canonical_name: bool = use_mention_as_canonical_name
        self.device: str = device

        self.n_relations: int = len(self.vocab_relation)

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

        # Entity-level classification
        if self.use_entity_loss:
            self.entity_linear: nn.Linear = nn.Linear(self.hidden_dim, 2)

        # DocRE classification
        if self.use_localized_context_pooling:
            self.linear_head: nn.Linear = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
            self.linear_tail: nn.Linear = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        else:
            self.linear_head = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.linear_tail = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.block_bilinear: nn.Linear = nn.Linear(
            self.hidden_dim * self.bilinear_block_size,
            self.n_relations
        )

        ########################
        # Preprocessor
        ########################

        self.preprocessor: MAATLOPPreprocessor = MAATLOPPreprocessor(
            tokenizer=self.tokenizer,
            max_seg_len=self.max_seg_len,
            entity_dict=self.entity_dict,
            entity_seq_length=self.entity_seq_length,
            vocab_relation=self.vocab_relation,
            possible_head_entity_types=self.possible_head_entity_types,
            possible_tail_entity_types=self.possible_tail_entity_types,
            use_mention_as_canonical_name=self.use_mention_as_canonical_name
        )

        ########################
        # Loss function
        ########################

        self.entity_loss_function: nn.CrossEntropyLoss = nn.CrossEntropyLoss(reduction="none")
        self.pair_loss_function: AdaptiveThresholdingLoss = AdaptiveThresholdingLoss()

    def _initialize_bert_and_tokenizer(
        self,
        pretrained_model_name_or_path: str
    ) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
        bert: PreTrainedModel = AutoModel.from_pretrained(
            pretrained_model_name_or_path,
            return_dict=True,
            attn_implementation="eager"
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
        document: Document
    ) -> dict[str, Any]:
        return self.preprocessor.preprocess(document=document)
 
    def tensorize(self, preprocessed_data: dict[str, Any], compute_loss: bool) -> dict[str, Any]:
        model_input: dict[str, Any] = {}

        model_input["compute_loss"] = compute_loss

        # (n_entities, max_seg_len)
        model_input["segments_id"] = torch.tensor(
            preprocessed_data["bert_input"]["segments_id"],
            device=self.device
        )

        # (n_entities, max_seg_len)
        model_input["segments_mask"] = torch.tensor(
            preprocessed_data["bert_input"]["segments_mask"],
            device=self.device
        )

        # (n_entities, max_seg_len)
        model_input["segments_token_type_id"] = torch.tensor(
            preprocessed_data["bert_input"]["segments_token_type_id"],
            device=self.device
        )

        # (n_entity_pairs,)
        model_input["pair_head_entity_indices"] = torch.tensor(
            preprocessed_data["pair_head_entity_indices"],
            device=self.device
        )

        # (n_entity_pairs,)
        model_input["pair_tail_entity_indices"] = torch.tensor(
            preprocessed_data["pair_tail_entity_indices"],
            device=self.device
        )

        if not compute_loss:
            return model_input

        if self.use_entity_loss:
            # (n_entities,)
            model_input["entity_gold_labels"] = torch.tensor(
                preprocessed_data["entity_gold_labels"],
                device=self.device
            ).to(torch.long)

        # (n_entity_pairs, n_relations)
        model_input["pair_gold_relation_labels"] = torch.tensor(
            preprocessed_data["pair_gold_relation_labels"],
            device=self.device
        ).to(torch.float)

        return model_input

    def forward(
        self,
        segments_id: torch.Tensor,
        segments_mask: torch.Tensor,
        segments_token_type_id: torch.Tensor,
        pair_head_entity_indices: torch.Tensor,
        pair_tail_entity_indices: torch.Tensor,
        compute_loss: bool,
        entity_gold_labels: torch.Tensor | None = None,
        pair_gold_relation_labels: torch.Tensor | None = None,
    ) -> ModelOutput:
        """
        Shapes
        ----------
        segments_id : (n_entities, max_seg_len)
        segments_mask : (n_entities, max_seg_len)
        segments_token_type_id : (n_entities, max_seg_len)
        pair_head_entity_indices : (n_entity_pairs,)
        pair_tail_entity_indices : (n_entity_pairs,)
        entity_gold_labels : (n_entities,)
        pair_gold_relation_labels : (n_entity_pairs, n_relations)
        """
        # Encode tokens by BERT
        # (n_entities, max_seg_len, hidden_dim)
        # (n_entities, n_heads, max_seg_len, max_seg_len)
        segments_vec: torch.Tensor
        segments_att: torch.Tensor
        segments_vec, segments_att = self.encode_tokens(
            segments_id=segments_id,
            segments_mask=segments_mask,
            segments_token_type_id=segments_token_type_id
        )

        # Get [CLS] vectors
        # (n_entities, hidden_dim)
        entity_vectors: torch.Tensor = segments_vec[:, 0, :]

        if self.use_entity_loss:
            # Compute entity-level logits by a linear layer
            # (n_entities, 2)
            entity_logits: torch.Tensor = self.entity_linear(entity_vectors)

        # Expand the entity vectors to entity pair
        # (n_entity_pairs, hidden_dim), (n_entity_pairs, hidden_dim)
        pair_head_entity_vectors: torch.Tensor
        pair_tail_entity_vectors: torch.Tensor
        (
            pair_head_entity_vectors,
            pair_tail_entity_vectors
        ) = self.expand_entity_vectors(
            entity_vectors=entity_vectors,
            pair_head_entity_indices=pair_head_entity_indices,
            pair_tail_entity_indices=pair_tail_entity_indices
        )

        # Compute entity-pair context vectors (Localized Context Pooling)
        if self.use_localized_context_pooling:
            # (n_entity_pairs, hidden_dim)
            pair_context_vectors: torch.Tensor | None = self.compute_entity_pair_context_vectors(
                segments_vec=segments_vec,
                segments_att=segments_att,
                segments_mask=segments_mask,
                segments_token_type_id=segments_token_type_id,
                pair_head_entity_indices=pair_head_entity_indices,
                pair_tail_entity_indices=pair_tail_entity_indices
            )
        else:
            # (n_entity_pairs, hidden_dim)
            pair_context_vectors = None

        # Compute pair-level logits by block bilinear
        # (n_entity_pairs, n_relations)
        pair_logits: torch.Tensor = self.compute_logits_by_block_bilinear(
            pair_head_entity_vectors=pair_head_entity_vectors,
            pair_tail_entity_vectors=pair_tail_entity_vectors,
            pair_context_vectors=pair_context_vectors
        )

        if not compute_loss:
            if self.use_entity_loss:
                return ModelOutput(
                    entity_logits=entity_logits,
                    pair_logits=pair_logits
                )
            else:
                return ModelOutput(
                    pair_logits=pair_logits
                )

        if self.use_entity_loss:
            # Compute entity-level loss (summed over entities)
            # (n_entities,)
            entity_loss: torch.Tensor = self.entity_loss_function(
                entity_logits,
                entity_gold_labels
            )
            entity_loss = entity_loss.sum() # Scalar

            n_entities: int = len(entity_gold_labels)

        # Compute pair-level loss (summed over valid pairs)
        # (n_entity_pairs,)
        pair_loss: torch.Tensor = self.pair_loss_function(
            pair_logits,
            pair_gold_relation_labels
        )
        pair_loss = pair_loss.sum() # Scalar

        # Compute pair-level accuracy (summed over valid triples)
        # (n_entity_pairs, n_relations)
        pair_pred_relation_labels: torch.Tensor \
            = self.pair_loss_function.get_labels(logits=pair_logits)
        # (n_entity_pairs, n_relations)
        pair_acc: torch.Tensor | float = (
            pair_pred_relation_labels == pair_gold_relation_labels
        ).to(torch.float)
        pair_acc = pair_acc.sum().item() # float

        n_valid_pairs: int
        n_relations: int
        n_valid_pairs, n_relations = pair_gold_relation_labels.shape
        n_valid_triples: int = n_valid_pairs * n_relations

        if self.use_entity_loss:
            return ModelOutput(
                pair_logits=pair_logits,
                pair_loss=pair_loss,
                pair_acc=pair_acc,
                n_valid_pairs=n_valid_pairs,
                n_valid_triples=n_valid_triples,
                #
                entity_logits=entity_logits,
                entity_loss=entity_loss,
                n_entities=n_entities,
            )
        else:
            return ModelOutput(
                pair_logits=pair_logits,
                pair_loss=pair_loss,
                pair_acc=pair_acc,
                n_valid_pairs=n_valid_pairs,
                n_valid_triples=n_valid_triples,
            )

    ################
    # Subfunctions
    ################

    def encode_tokens(
        self,
        segments_id: torch.Tensor,
        segments_mask: torch.Tensor,
        segments_token_type_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Shapes
        ----------
        segments_id : (n_entities, max_seg_len)
        segments_mask : (n_entities, max_seg_len)
        segments_token_type_id : (n_entities, max_seg_len)
        Output 1 : (n_entities, max_seg_len, hidden_dim)
        Output 2 : (n_entities, n_heads, max_seg_len, hidden_dim)
        """
        bert_output: ModelOutput = self.bert(
            input_ids=segments_id,
            attention_mask=segments_mask,
            token_type_ids=segments_token_type_id,
            output_attentions=True,
            output_hidden_states=False
        )
        # (n_entities, max_seg_len, hidden_dim)
        segments_vec: torch.Tensor = bert_output["last_hidden_state"]
        # (n_bert_layers, n_entities, n_heads, max_seg_len, max_seg_len)
        segments_att: tuple[torch.Tensor, ...] | torch.Tensor = bert_output["attentions"]
        # (n_entities, n_heads, max_seg_len, max_seg_len)
        segments_att = segments_att[-1]
        return segments_vec, segments_att

    def expand_entity_vectors(
        self,
        entity_vectors: torch.Tensor,
        pair_head_entity_indices: torch.Tensor,
        pair_tail_entity_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Shapes
        ----------
        entity_vectors : (n_entities, hidden_dim)
        pair_head_entity_indices : (n_entity_pairs,)
        pair_tail_entity_indices : (n_entity_pairs,)
        Output 1 : (n_entity_pairs, hidden_dim)
        Output 2 : (n_entity_pairs, hidden_dim)
        """
        # Expand the entity vectors
        # (n_entity_pairs, hidden_dim)
        pair_head_entity_vectors: torch.Tensor = entity_vectors[pair_head_entity_indices]
        # (n_entity_pairs, hidden_dim)
        pair_tail_entity_vectors: torch.Tensor = entity_vectors[pair_tail_entity_indices]
        return pair_head_entity_vectors, pair_tail_entity_vectors

    def compute_entity_pair_context_vectors(
        self,
        segments_vec: torch.Tensor,
        segments_att: torch.Tensor,
        segments_mask: torch.Tensor,
        segments_token_type_id: torch.Tensor,
        pair_head_entity_indices: torch.Tensor,
        pair_tail_entity_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Shapes
        ----------
        segments_vec : (n_entities, max_seg_len, hidden_dim)
        segments_att : (n_entities, n_heads, max_seg_len, max_seg_len)
        segments_mask : (n_entities, max_seg_len)
        segments_token_type_id : (n_entities, max_seg_len)
        pair_head_entity_indices : (n_entity_pairs,)
        pair_tail_entity_indices : (n_entity_pairs,)
        Output : (n_entity_pairs, hidden_dim)
        """
        n_entities: int = segments_vec.shape[0]

        # The number of text-side tokens
        # Remove "[SEP]" from the count
        # (n_entities,)
        text_seq_lengths: torch.Tensor = segments_token_type_id.sum(dim=1) - 1
        text_seq_mask: torch.Tensor = segments_token_type_id.to(torch.bool)

        # First, for each entity, obtain token embeddings in the text-side sequence
        entity_token_vectors: list[torch.Tensor] | torch.Tensor = []
        for e_i in range(n_entities):
            # Remove the "[SEP]" embedding
            # (n_tokens_for_this_entity, hidden_dim)
            entity_tok_vecs: torch.Tensor = segments_vec[e_i, text_seq_mask[e_i]][:-1]
            # (max_seg_len, hidden_dim)
            entity_tok_vecs = F.pad(
                entity_tok_vecs,
                (0, 0, 0, self.max_seg_len - text_seq_lengths[e_i])
            )
            entity_token_vectors.append(entity_tok_vecs.unsqueeze(0))
        # (n_entities, max_seg_len, hidden_dim)
        entity_token_vectors = torch.cat(entity_token_vectors, dim=0)

        # Second, for each entity, obtain attentions to the text-side sequence
        # Pool the attentions over the heads, c.f., SAIS (Xiao et al., 2022)
        # (n_entities, max_seg_len, max_seg_len)
        segments_att = segments_att.sum(dim=1)
        # Extract attentions from the first token in the entity-side sequence
        #   to the text-side sequence.
        # index=1 is for the first entity-side token (index=0 is for [CLS])
        # (n_entities, max_seg_len)
        segments_att = segments_att[:, 1]
        entity_attentions: list[torch.Tensor] | torch.Tensor = []
        for e_i in range(n_entities):
            # (n_tokens_for_this_entity,)
            entity_att: torch.Tensor = segments_att[e_i, text_seq_mask[e_i]][:-1]
            # (max_seg_len,)
            entity_att = F.pad(
                entity_att,
                (0, self.max_seg_len - text_seq_lengths[e_i])
            )
            entity_attentions.append(entity_att.unsqueeze(0))
        # (n_entities, max_seg_len)
        entity_attentions = torch.cat(entity_attentions, dim=0)
        # Normalize the entity-level attentions
        # entity_attentions = entity_attentions / (
        #     entity_attentions.sum(dim=1, keepdim=True) + 1e-10
        # )

        # Third, compute entity-pair-level attentions
        # (n_entity_pairs, max_seg_len)
        pair_head_attentions: torch.Tensor = entity_attentions[pair_head_entity_indices]
        # (n_entity_pairs, max_seg_len)
        pair_tail_attentions: torch.Tensor = entity_attentions[pair_tail_entity_indices]
        # (n_entity_pairs, max_seg_len)
        pair_attentions: torch.Tensor = pair_head_attentions * pair_tail_attentions
        # Normalize the pair-level attentions
        pair_attentions = pair_attentions / (
            pair_attentions.sum(dim=1, keepdim=True) + 1e-10
        )

        # Fourth, compute entity-pair-level token vecotrs
        # (n_entity_pairs, max_seg_len, hidden_dim)
        pair_head_token_vectors: torch.Tensor = entity_token_vectors[pair_head_entity_indices]
        # (n_entity_pairs, max_seg_len, hidden_dim)
        pair_tail_token_vectors: torch.Tensor = entity_token_vectors[pair_tail_entity_indices]
        # (n_entity_pairs, max_seg_len, hidden_dim)
        pair_token_vectors: torch.Tensor = pair_head_token_vectors + pair_tail_token_vectors

        # Lastly, compute entity-pair-level context vectors
        # (n_entity_pairs, hidden_dim)
        pair_context_vectors: torch.Tensor = contract(
            "pld,pl->pd",
            pair_token_vectors,
            pair_attentions
        )

        return pair_context_vectors

    def compute_logits_by_block_bilinear(
        self,
        pair_head_entity_vectors: torch.Tensor,
        pair_tail_entity_vectors: torch.Tensor,
        pair_context_vectors: torch.Tensor | None
    ) -> torch.Tensor:
        """
        Shapes
        ----------
        pair_head_entity_vectors : (n_entity_pairs, hidden_dim)
        pair_tail_entity_vectors : (n_entity_pairs, hidden_dim)
        pair_context_vectors : (n_entity_pairs, hidden_dim)
        Output : (n_entity_pairs, n_relations)
        """
        n_entity_pairs: int = len(pair_head_entity_vectors)

        if self.use_localized_context_pooling:
            zh: torch.Tensor = torch.cat(
                [pair_head_entity_vectors, pair_context_vectors],
                dim=1
            )
            zt: torch.Tensor = torch.cat(
                [pair_tail_entity_vectors, pair_context_vectors],
                dim=1
            )
        else:
            zh = pair_head_entity_vectors
            zt = pair_tail_entity_vectors

        zh = torch.tanh(self.linear_head(zh))
        zt = torch.tanh(self.linear_tail(zt))

        zh = zh.view(
            n_entity_pairs,
            self.hidden_dim // self.bilinear_block_size,
            self.bilinear_block_size
        )
        zt = zt.view(
            n_entity_pairs,
            self.hidden_dim // self.bilinear_block_size,
            self.bilinear_block_size
        )
        # (n_entity_pairs, hidden_dim * bilinear_block_size)
        input_to_block_bilinear: torch.Tensor = (
            zh.unsqueeze(3) * zt.unsqueeze(2)
        ).view(n_entity_pairs, self.hidden_dim * self.bilinear_block_size)

        # (n_entity_pairs, n_relations)
        logits: torch.Tensor = self.block_bilinear(input_to_block_bilinear)

        return logits


class MAATLOPPreprocessor:

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_seg_len: int,
        entity_dict: dict[str, EntityPage],
        entity_seq_length: int,
        vocab_relation: dict[str, int],
        possible_head_entity_types: list[str] | None = None,
        possible_tail_entity_types: list[str] | None = None,
        use_mention_as_canonical_name: bool = False,
    ) -> None:
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.max_seg_len: int = max_seg_len
        self.entity_dict: dict[str, EntityPage] = entity_dict
        self.entity_seq_length: int = entity_seq_length
        self.vocab_relation: dict[str, int] = vocab_relation
        self.possible_head_entity_types: list[str] | None = possible_head_entity_types
        self.possible_tail_entity_types: list[str] | None = possible_tail_entity_types
        self.use_mention_as_canonical_name: bool = use_mention_as_canonical_name

        self.special_entity_sep_marker: str = ":"

    def preprocess(
        self,
        document: Document
    ) -> dict[str, Any]:
        preprocessed_data: dict[str, Any] = OrderedDict()

        #####
        # doc_key: str
        # sentences: list[list[str]]
        # mentions: list[MentionTuple]
        # entities: list[EntityTuple]
        # relations: list[TripleTuple]
        #####

        preprocessed_data["doc_key"] = document["doc_key"]

        sentences: list[list[str]] = [s.split() for s in document["sentences"]]
        preprocessed_data["sentences"] = sentences

        mentions: list[MentionTuple] = [
            MentionTuple(
                None,
                m["name"],
                m["entity_type"],
                m["entity_id"]
            )
            for m in document["mentions"]
        ] # list[MentionTuple]
        preprocessed_data["mentions"] = mentions

        entities: list[EntityTuple] = [
            EntityTuple(
                e["mention_indices"],
                e["entity_type"],
                e["entity_id"],
                e["is_dummy"] if "is_dummy" in e else True
            )
            for e in document["entities"]
        ] # list[EntityTuple]
        preprocessed_data["entities"] = entities

        with_supervision: bool = True if "relations" in document else False
        if with_supervision:
            relations: list[TripleTuple] = [
                TripleTuple(r["arg1"], r["relation"], r["arg2"])
                for r in document["relations"]
            ] # list[TripleTuple]
            preprocessed_data["relations"] = relations

        #####
        # mention_index_to_entity_index: list[int | None]
        #####

        # Mention index to entity index
        # NOTE: Although a single mention may belong to multiple entities,
        #   we assign only one entity index to each mention
        mention_index_to_entity_index: list[int | None] = [None] * len(mentions) # list[int | None]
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
        # segments_token_type_id: list[list[int]]
        #####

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
            entities=entities,
            mentions=mentions if self.use_mention_as_canonical_name else None
        )
        bert_input: dict[str, Any] = {}
        bert_input["segments"] = segments
        bert_input["segments_id"] = segments_id
        bert_input["segments_mask"] = segments_mask
        bert_input["segments_token_type_id"] = segments_token_type_id
        preprocessed_data["bert_input"] = bert_input

        #####
        # pair_head_entity_indices: list[int]
        # pair_tail_entity_indices: list[int]
        # pair_gold_relation_labels: list[list[int]]
        #####

        not_include_entity_pairs: list[tuple[int, int]] | None = None
        if "not_include_pairs" in document:
            # list[tuple[EntityIndex, EntityIndex]]
            epairs: list[tuple[int, int]] = [
                (epair["arg1"], epair["arg2"])
                for epair in document["not_include_pairs"]
            ]
            not_include_entity_pairs \
                = [(e1,e2) for e1,e2 in epairs] + [(e2,e1) for e1,e2 in epairs]

        pair_head_entity_indices: list[int] | np.ndarray = [] # list[int]
        pair_tail_entity_indices: list[int] | np.ndarray = [] # list[int]
        if with_supervision:
            pair_gold_relation_labels: list[list[int]] | np.ndarray = [] # list[list[int]]

        for head_entity_i in range(len(entities)):
            for tail_entity_i in range(len(entities)):
                # Skip diagonal
                if head_entity_i == tail_entity_i:
                    continue

                # Skip based on entity types if specified
                # e.g, Skip chemical-chemical, disease-disease,
                #      and disease-chemical pairs for CDR.
                if (
                    (self.possible_head_entity_types is not None)
                    and
                    (self.possible_tail_entity_types is not None)
                ):
                    head_entity_type: str = entities[head_entity_i].entity_type
                    tail_entity_type: str = entities[tail_entity_i].entity_type
                    if not (
                        (head_entity_type in self.possible_head_entity_types)
                        and
                        (tail_entity_type in self.possible_tail_entity_types)
                    ):
                        continue

                # Skip "not_include" pairs if specified
                if not_include_entity_pairs is not None:
                    if (head_entity_i, tail_entity_i) \
                            in not_include_entity_pairs:
                        continue

                pair_head_entity_indices.append(head_entity_i)
                pair_tail_entity_indices.append(tail_entity_i)

                if with_supervision:
                    rels: list[str] = self.find_relations(
                        arg1=head_entity_i,
                        arg2=tail_entity_i,
                        relations=relations
                    )
                    multilabel_positive_indicators: list[int] \
                        = [0] * len(self.vocab_relation)
                    if len(rels) == 0:
                        # Found no gold relation for this entity pair
                        multilabel_positive_indicators[0] = 1
                    else:
                        for rel in rels:
                            rel_id: int = self.vocab_relation[rel]
                            multilabel_positive_indicators[rel_id] = 1
                    pair_gold_relation_labels.append(
                        multilabel_positive_indicators
                    )

        pair_head_entity_indices = np.asarray(pair_head_entity_indices)
        pair_tail_entity_indices = np.asarray(pair_tail_entity_indices)
        preprocessed_data["pair_head_entity_indices"] = pair_head_entity_indices
        preprocessed_data["pair_tail_entity_indices"] = pair_tail_entity_indices
        if with_supervision:
            pair_gold_relation_labels = np.asarray(pair_gold_relation_labels)
            preprocessed_data["pair_gold_relation_labels"] \
                = pair_gold_relation_labels

        #####
        # entity_gold_labels: list[int]
        #####
        entity_gold_labels: list[int] = [int(e.is_dummy) for e in entities]
        preprocessed_data["entity_gold_labels"] = entity_gold_labels

        return preprocessed_data

    #####
    # Subfunctions
    #####

    def tokenize_and_split(
        self,
        sentences: list[list[str]],
        entities: list[EntityTuple],
        mentions: list[MentionTuple]
    ) -> tuple[
        list[list[str]],
        list[list[int]],
        list[list[int]],
        list[list[int]]
    ]:
        # Make entity-side sequence
        entity_seqs: list[str] = [] # list[str]
        for ent in entities:
            entity_id: str = ent.entity_id
            epage: EntityPage = self.entity_dict[entity_id]
            if self.use_mention_as_canonical_name:
                m_i: int = ent.mention_indices[0]
                canonical_name: str = mentions[m_i].name
            else:
                canonical_name = epage["canonical_name"]
            # synonyms = epage["synonyms"]
            description: str = epage["description"]
            # "<canonical name> : <description>"
            entity_seq: str = " ".join([
                canonical_name,
                self.special_entity_sep_marker,
                description
            ])
            entity_seq = " ".join(entity_seq.split(" ")[:self.entity_seq_length])
            entity_seqs.append(entity_seq)
        # Make text-side sequence
        text_seq: str = " ".join(utils.flatten_lists(sentences)) # str
        # Combine and tokenize the sequences
        # [CLS] <canonical name> : <description> [SEP] <text> [SEP]
        inputs: BatchEncoding = self.tokenizer(
            entity_seqs,
            [text_seq] * len(entity_seqs),
            max_length=self.max_seg_len,
            padding=True,
            truncation="only_second",
            return_overflowing_tokens=False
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

    def find_relations(self, arg1: int, arg2: int, relations: list[TripleTuple]) -> list[str]:
        rels: list[str] = [] # list[str]
        for triple in relations:
            if triple.arg1 == arg1 and triple.arg2 == arg2:
                rels.append(triple.relation)
        return rels

