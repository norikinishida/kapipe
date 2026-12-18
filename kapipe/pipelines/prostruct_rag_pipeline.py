from __future__ import annotations

import copy
from datetime import datetime
import logging
import os
from typing import Any

import networkx as nx
from tqdm import tqdm

from .. import utils
from ..datatypes import Passage, Question, QuestionWithAnswer
from ..graph_retrieval.base import BaseGraphRetriever
from ..passage_graph_construction.base import BasePassageGraphConstructor
from ..passage_retrieval.base import BasePassageRetriever
from ..proposition_extraction.base import BasePropositionExtractor
from ..proposition_relation_extraction.base import BasePropositionRelationExtractor
from ..proposition_relation_refinement.base import BasePropositionRelationRefiner
from ..qa.base import BaseQA


logger: logging.Logger = logging.getLogger(__name__)


class ProStructRAGPipeline:
    """Pipeline for running the full ProStruct-RAG workflow or one component."""

    def __init__(
        self,
        proposition_extraction: BasePropositionExtractor,
        intermediate_passage_retrieval: BasePassageRetriever,
        proposition_relation_extraction: BasePropositionRelationExtractor,
        proposition_relation_refinement: BasePropositionRelationRefiner,
        passage_graph_construction: BasePassageGraphConstructor,
        passage_retrieval: BasePassageRetriever,
        graph_retrieval: BaseGraphRetriever,
        qa: BaseQA,
    ) -> None:

        self.proposition_extraction: BasePropositionExtractor = proposition_extraction
        self.intermediate_passage_retrieval: BasePassageRetriever = (
            intermediate_passage_retrieval
        )
        self.proposition_relation_extraction: BasePropositionRelationExtractor = (
            proposition_relation_extraction
        )
        self.proposition_relation_refinement: BasePropositionRelationRefiner = (
            proposition_relation_refinement
        )
        self.passage_graph_construction: BasePassageGraphConstructor = (
            passage_graph_construction
        )
        self.passage_retrieval: BasePassageRetriever = passage_retrieval
        self.graph_retrieval: BaseGraphRetriever = graph_retrieval
        self.qa: BaseQA = qa

    ####################
    # Indexing
    ####################

    def make_index(
        self,
        # Input
        passages: list[Passage],
        # Output directory
        index_dir: str,
        # Component-specific arguments
        top_k: int,
        prefilter_k: int,
        search_batch_size: int,
        intermediate_passage_retrieval_indexing_kwargs: dict[str, Any] | None = None,
        passage_retrieval_indexing_kwargs: dict[str, Any] | None = None,
        # Pipeline-specific arguments
        use_timestamp_for_candidate_filtering_and_sorting: bool = True,
        # Target component
        target_component: str | None = None,
        # Batch API
        batch_mode: str | None = None,
        batch_dir: str | None = None,
    ) -> None:
        """Build the full index or run one selected indexing component."""

        # Use empty mappings when optional mappings are omitted
        if intermediate_passage_retrieval_indexing_kwargs is None:
            intermediate_passage_retrieval_indexing_kwargs = {}
        if passage_retrieval_indexing_kwargs is None:
            passage_retrieval_indexing_kwargs = {}

        # Validate the target component
        valid_target_components: list[str] = [
            "proposition_extraction",
            "proposition_relation_extraction",
            "proposition_relation_refinement",
            "passage_graph_construction",
            "passage_retrieval_indexing",
        ]
        if target_component is not None:
            if target_component not in valid_target_components:
                raise ValueError(
                    f"Unknown target_component: {target_component}. "
                    f"Expected one of: {valid_target_components}."
                )

        # Validate that a target component is specified when using batch mode
        if batch_mode is not None:
            if target_component is None:
                raise ValueError(
                    "`target_component` is required when `batch_mode` is specified."
                )

        # Create the common destination for every indexing artifact
        utils.mkdir(index_dir)

        # Store the keys for the current target passages
        target_passage_keys: set[str] = {
            passage["passage_key"]
            for passage in passages
        }

        #################################
        # [Step 1] Proposition Extraction
        #################################

        # Extract propositions
        if (
            target_component is None
            or target_component == "proposition_extraction"
        ):
            # Apply the Proposition Extraction component to the passages
            if batch_mode is None:
                new_propositions: list[Passage] = []
                for passage in tqdm(passages, desc="Extracting propositions"):
                    propositions_for_passage: list[Passage] = (
                        self.proposition_extraction.extract(
                            passage=passage,
                        )
                    )
                    new_propositions.extend(propositions_for_passage)
                logger.info(
                    f"Extracted {len(new_propositions)} propositions "
                    f"from {len(passages)} passages"
                )

            elif batch_mode == "submit":
                # Submit prompts 
                batch_ids: list[str] = self.proposition_extraction.submit_batch(
                    passages=passages
                )
                utils.mkdir(batch_dir)
                utils.write_json(
                    os.path.join(batch_dir, "batch_ids.json"),
                    batch_ids,
                )
                logger.info(f"Submitted batches {batch_ids}")

            elif batch_mode == "fetch":
                # Fetch and process the responses
                batch_ids: list[str] = utils.read_json(
                    os.path.join(batch_dir, "batch_ids.json")
                )
                new_propositions: list[Passage] = (
                    self.proposition_extraction.fetch_and_process_batch(
                        passages=passages,
                        batch_ids=batch_ids,
                    )
                )
                logger.info(
                    f"Extracted {len(new_propositions)} propositions "
                    f"from {len(passages)} passages"
                )

            else:
                raise ValueError(
                    f"Invalid batch_mode: {batch_mode}. "
                    "Expected None, 'submit', or 'fetch'."
                )

            if batch_mode != "submit":
                # Check if there are existing propositions and read them if available
                output_propositions_path: str = os.path.join(
                    index_dir, "propositions.jsonl"
                )
                if os.path.exists(output_propositions_path):
                    existing_propositions: list[Passage] = utils.read_jsonl(
                        output_propositions_path,
                    ) 
                else:
                    existing_propositions = []

                # Save the Proposition Extraction results
                utils.write_jsonl(
                    output_propositions_path,
                    existing_propositions + new_propositions,
                )

        #################################
        # [Step 2] Proposition Relation Extraction
        #################################

        # Extract proposition relations
        if (
            target_component is None
            or target_component == "proposition_relation_extraction"
        ):
            # Load inputs for standalone execution
            if target_component is not None:
                _propositions: list[Passage] = utils.read_jsonl(
                    os.path.join(index_dir, "propositions.jsonl")
                )

                # Split propositions into new and existing
                # based on the target passage keys.
                new_propositions: list[Passage] = [
                    proposition
                    for proposition in _propositions
                    if proposition["source_passage_key"] in target_passage_keys
                ]
                existing_propositions: list[Passage] = [
                    proposition
                    for proposition in _propositions
                    if proposition["source_passage_key"] not in target_passage_keys
                ]

            #################################
            # Pipeline-specific processing
            #################################

            # Validate the intermediate retrieval arguments
            if top_k <= 0:
                raise ValueError("top_k must be greater than 0.")
            if search_batch_size <= 0:
                raise ValueError("search_batch_size must be greater than 0.")

            # Build the intermediate retrieval index for propositions
            intermediate_index_dir: str = os.path.join(
                index_dir,
                "intermediate_passage_retrieval_index",
            )
            self.intermediate_passage_retrieval.make_index(
                passages=existing_propositions + new_propositions,
                index_dir=intermediate_index_dir,
                **intermediate_passage_retrieval_indexing_kwargs,
            )

            # Retrieve candidate propositions in batches
            batch_retrieved_propositions: list[list[Passage]] = []
            for begin_i in range(0, len(new_propositions), search_batch_size):
                batch_in: list[Passage] = new_propositions[
                    begin_i:begin_i+search_batch_size
                ]
                batch_out: list[list[Passage]] = (
                    self.intermediate_passage_retrieval.search(
                        queries=[proposition["text"] for proposition in batch_in],
                        top_k=prefilter_k,
                    )
                )
                batch_retrieved_propositions.extend(batch_out)

            # Filter and order candidate tails
            batch_tail_propositions: list[list[Passage]] = []
            for head_proposition, retrieved_propositions in zip(
                new_propositions,
                batch_retrieved_propositions,
            ):
                tail_propositions: list[Passage] = []

                if use_timestamp_for_candidate_filtering_and_sorting:
                    # Parse the head timestamp
                    head_timestamp: datetime = datetime.strptime(
                        head_proposition["timestamp"],
                        "%Y-%m-%d",
                    )

                for retrieved_proposition in retrieved_propositions:
                    # Remove the head proposition from its own candidates
                    if (
                        retrieved_proposition["passage_key"]
                        == head_proposition["passage_key"]
                    ):
                        continue

                    # Remove propositions published after the head proposition
                    if use_timestamp_for_candidate_filtering_and_sorting:
                        tail_timestamp: datetime = datetime.strptime(
                            retrieved_proposition["timestamp"],
                            "%Y-%m-%d",
                        )
                        if head_timestamp < tail_timestamp:
                            continue

                    # Keep the highest-ranked candidates after filtering
                    tail_propositions.append(retrieved_proposition)
                    if len(tail_propositions) == top_k:
                        break

                # Order the selected tails chronologically
                if use_timestamp_for_candidate_filtering_and_sorting:
                    tail_propositions = sorted(
                        tail_propositions,
                        key=lambda proposition: datetime.strptime(
                            proposition["timestamp"],
                            "%Y-%m-%d",
                        ),
                    )

                batch_tail_propositions.append(tail_propositions)

            #################################
            # Proposition Relation Extraction
            #################################

            # Extract proposition relations for each proposition 
            if batch_mode is None:
                new_triples: list[dict[str, Any]] = []
                for head_proposition, tail_propositions in tqdm(
                    zip(new_propositions, batch_tail_propositions),
                    total=len(new_propositions),
                    desc="Extracting proposition relations",
                ):
                    triples_for_head: list[dict[str, Any]] = (
                        self.proposition_relation_extraction.extract(
                            head_proposition=head_proposition,
                            tail_propositions=tail_propositions,
                        )
                    )
                    new_triples.extend(triples_for_head)
                logger.info(
                    f"Extracted {len(new_triples)} triples from "
                    f"{len(new_propositions)} x "
                    f"{len(new_propositions) + len(existing_propositions)} proposition "
                    "pairs"
                )

            elif batch_mode == "submit":
                # Submit prompts
                batch_ids: list[str] = (
                    self.proposition_relation_extraction.submit_batch(
                        head_propositions=new_propositions,
                        batch_tail_propositions=batch_tail_propositions,
                    )
                )
                utils.mkdir(batch_dir)
                utils.write_json(
                    os.path.join(batch_dir, "batch_ids.json"),
                    batch_ids,
                )
                logger.info(f"Submitted batches {batch_ids}")

            elif batch_mode == "fetch":
                # Fetch and process the responses
                batch_ids: list[str] = utils.read_json(
                    os.path.join(batch_dir, "batch_ids.json")
                )
                new_triples: list[dict[str, Any]] = (
                    self.proposition_relation_extraction.fetch_and_process_batch(
                        head_propositions=new_propositions,
                        batch_tail_propositions=batch_tail_propositions,
                        batch_ids=batch_ids,
                    )
                )
                logger.info(
                    f"Extracted {len(new_triples)} triples from "
                    f"{len(new_propositions)} x "
                    f"{len(new_propositions) + len(existing_propositions)} proposition "
                    "pairs"
                )

            else:
                raise ValueError(
                    f"Invalid batch_mode: {batch_mode}. "
                    "Expected None, 'submit', or 'fetch'"
                )

            if batch_mode != "submit":
                # Check if there are existing triples and read them if available
                output_triples_path: str = os.path.join(
                    index_dir, "triples.json"
                )
                if os.path.exists(output_triples_path):
                    existing_triples: list[dict[str, Any]] = utils.read_json(
                        output_triples_path,
                    ) 
                else:
                    existing_triples = []

                # Save the Proposition Relation Extraction results 
                utils.write_json(output_triples_path, existing_triples + new_triples)

        #################################
        # [Step 3] Proposition Relation Refinement
        #################################

        # Refine proposition relations
        if (
            target_component is None
            or target_component == "proposition_relation_refinement"
        ):
            # Load inputs for standalone execution
            if target_component is not None:
                _triples: list[dict[str, Any]] = utils.read_json(
                    os.path.join(index_dir, "triples.json")
                )

                # Split triples into new and existing based on the target passage keys
                new_triples: list[dict[str, Any]] = [
                    triple
                    for triple in _triples
                    if triple["head"]["source_passage_key"] in target_passage_keys
                ]
                existing_triples: list[dict[str, Any]] = [
                    triple
                    for triple in _triples
                    if triple["head"]["source_passage_key"] not in target_passage_keys
                ]

            # Apply the Proposition Relation Refinement component to the triples
            if batch_mode is None:
                new_refined_triples: list[dict[str, Any]] = []
                n_deleted: int = 0
                for triple in tqdm(
                    new_triples,
                    desc="Refining proposition relations",
                ):
                    refined_triple: dict[str, Any] = (
                        self.proposition_relation_refinement.refine(
                            triple=triple,
                        )
                    )

                    # Remove triples classified as NOREL
                    if refined_triple["relation"] == "NOREL":
                        n_deleted += 1
                        continue
                    new_refined_triples.append(refined_triple)

                logger.info(
                    f"Refinement complete: {len(new_refined_triples)} triples kept, "
                    f"{n_deleted} triples removed"
                )

            elif batch_mode == "submit":
                # Submit prompts
                batch_ids: list[str] = (
                    self.proposition_relation_refinement.submit_batch(
                        triples=new_triples,
                    )
                )
                utils.mkdir(batch_dir)
                utils.write_json(
                    os.path.join(batch_dir, "batch_ids.json"),
                    batch_ids,
                )
                logger.info(f"Submitted batches {batch_ids}")

            elif batch_mode == "fetch":
                # Fetch and process the responses
                batch_ids: list[str] = utils.read_json(
                    os.path.join(batch_dir, "batch_ids.json")
                )
                tmp_refined_triples: list[dict[str, Any]] = (
                    self.proposition_relation_refinement.fetch_and_process_batch(
                        triples=new_triples,
                        batch_ids=batch_ids,
                    )
                )

                # Remove triples classified as NOREL
                new_refined_triples: list[dict[str, Any]] = []
                n_deleted: int = 0
                for refined_triple in tmp_refined_triples:
                    if refined_triple["relation"] == "NOREL":
                        n_deleted += 1
                        continue
                    new_refined_triples.append(refined_triple)

                logger.info(
                    f"Refinement complete: {len(new_refined_triples)} triples kept, "
                    f"{n_deleted} triples removed"
                )

            else:
                raise ValueError(
                    f"Invalid batch_mode: {batch_mode}. "
                    "Expected None, 'submit', or 'fetch'."
                )

            if batch_mode != "submit":
                # Check if there are existing refined triples and read them if available
                output_refined_triples_path: str = os.path.join(
                    index_dir,
                    "refined_triples.json",
                )
                if os.path.exists(output_refined_triples_path):
                    existing_refined_triples: list[dict[str, Any]] = utils.read_json(
                        output_refined_triples_path,
                    ) 
                else:
                    existing_refined_triples = []

                # Save the Proposition Relation Refinement results
                utils.write_json(
                    output_refined_triples_path,
                    existing_refined_triples + new_refined_triples,
                )

        #################################
        # [Step 4] Passage Graph Construction
        #################################

        # Construct the passage graph
        if (
            target_component is None
            or target_component == "passage_graph_construction"
        ):
            # Load inputs for standalone execution
            if target_component is not None:
                propositions: list[Passage] = utils.read_jsonl(
                    os.path.join(index_dir, "propositions.jsonl")
                )
                refined_triples: list[dict[str, Any]] = utils.read_json(
                    os.path.join(index_dir, "refined_triples.json")
                )
            else:
                # Merge existing and new propositions and refined triples
                propositions = existing_propositions + new_propositions
                refined_triples = existing_refined_triples + new_refined_triples

            # Apply the Passage Graph Construction component to the triples
            graph: nx.DiGraph = (
                self.passage_graph_construction.construct_passage_graph(
                    passages=propositions,
                    triples=refined_triples,
                )
            )

            # Show statistics
            _show_graph_statistics(graph)

            # Save the Passage Graph Construction results
            nx.write_graphml(
                graph,
                os.path.join(index_dir, "graph.graphml"),
            )

        #################################
        # [Step 5a] Passage Retrieval (Indexing)
        #################################

        # Build the passage retrieval index when the component is selected
        if (
            target_component is None
            or target_component == "passage_retrieval_indexing"
        ):
            # Load inputs for standalone execution
            if target_component is not None:
                propositions: list[Passage] = utils.read_jsonl(
                    os.path.join(index_dir, "propositions.jsonl")
                )
            else:
                # Merge existing and new propositions
                propositions = existing_propositions + new_propositions

            # Build index
            passage_retrieval_index_dir: str = os.path.join(
                index_dir,
                "passage_retrieval_index",
            )
            self.passage_retrieval.make_index(
                passages=propositions,
                index_dir=passage_retrieval_index_dir,
                **passage_retrieval_indexing_kwargs,
            )

    ####################
    # Inference
    ####################

    def load_index(
        self,
        index_dir: str,
    ) -> None:
        """Load all necessary indices for inference."""
        self.passage_retrieval.load_index(
            index_dir=os.path.join(index_dir, "passage_retrieval_index")
        )
        graph: nx.DiGraph = nx.read_graphml(
            os.path.join(index_dir, "graph.graphml")
        )
        self.graph_retrieval.make_index(graph=graph)

    def infer(
        self,
        # Input
        questions: list[Question],
        # Component-specific arguments
        top_k: int,
        hop_size: int,
        # Pipeline-specific arguments
        remove_same_timestamp_updates: bool = True,
        use_timestamp_for_verbalization: bool = True,
        append_question_timestamp: bool = True,
        # Batch API
        batch_mode: str | None = None,
        batch_dir: str | None = None,
    ) -> list[QuestionWithAnswer] | None:
        """Run all inference components and answer one question."""

        # Process each question individually
        question_with_time_list: list[Question] = []
        anchor_propositions_list: list[list[Passage]] = []
        nodes_list: list[list[dict[str, Any]]] = []
        edges_list: list[list[dict[str, Any]]] = []
        filtered_edges_list: list[list[dict[str, Any]]] = []
        for question in tqdm(questions, desc="Answering questions"):

            #################################
            # [Step 5b] Passage Retrieval (Search)
            #################################

            # Search top-k anchor propositions for the question
            anchor_propositions: list[Passage] = self.passage_retrieval.search(
                queries=[question["question"]],
                top_k=top_k,
            )[0]
            anchor_propositions_list.append(anchor_propositions)

            #################################
            # [Step 6] Graph Retrieval
            #################################

            # Extract the anchor node IDs for the current question
            anchor_node_ids: list[str] = [
                prop["passage_key"]
                for prop in anchor_propositions
            ]

            # Retrieve neighboring nodes and edges based on the anchor propositions
            nodes: list[dict[str, Any]]
            edges: list[dict[str, Any]]
            nodes, edges = self.graph_retrieval.search(
                anchor_node_ids=anchor_node_ids,
                hop_size=hop_size,
            )
            nodes_list.append(nodes)
            edges_list.append(edges)

            #################################
            # Pipeline-specific processing
            #################################

            # Remove same-timestamp update edges when requested
            filtered_edges: list[dict[str, Any]] = []
            for edge in edges:
                if remove_same_timestamp_updates:
                    relation: str = edge["relation"].lower()
                    if relation == "updates":
                        head_timestamp: str = nodes[edge["head"]]["timestamp"]
                        tail_timestamp: str = nodes[edge["tail"]]["timestamp"]
                        if head_timestamp == tail_timestamp:
                            continue
                filtered_edges.append(edge)
            filtered_edges_list.append(filtered_edges)

        #################################
        # [Step 7] Answer Generation
        #################################

        if batch_mode is None:
            result_answers: list[QuestionWithAnswer] = []
            for (
                question,
                anchor_propositions,
                nodes,
                edges,
                filtered_edges,
            ) in zip(
                questions,
                anchor_propositions_list,
                nodes_list,
                edges_list,
                filtered_edges_list,
            ):
                # Format the subgraph into a context text
                context_text: str = self._verbalize_graph(
                    nodes=nodes,
                    edges=filtered_edges,
                    use_timestamp_for_verbalization=use_timestamp_for_verbalization,
                )

                # Add the question timestamp to the question text if required
                question_with_time: Question = copy.deepcopy(question)
                if append_question_timestamp:
                    question_text: str = question["question"].strip()
                    timestamp: str = question["timestamp"].strip()
                    question_with_time["question"] = (
                        f"{question_text} (Date: {timestamp})"
                    )

                # Generate the final answer
                result_answer: QuestionWithAnswer = self.qa.answer(
                    question=question_with_time,
                    context_texts=[context_text],
                )

                # Preserve intermediate results
                result_answer["anchor_propositions"] = anchor_propositions
                result_answer["nodes"] = nodes
                result_answer["edges"] = edges
                result_answer["filtered_edges"] = filtered_edges

                result_answers.append(result_answer)

        elif batch_mode == "submit":
            context_texts_list: list[list[str]] = []
            question_with_time_list: list[Question] = []
            for question, nodes, filtered_edges in zip(
                questions, nodes_list, filtered_edges_list
            ):
                # Format the subgraph into a context text
                context_text: str = self._verbalize_graph(
                    nodes=nodes,
                    edges=filtered_edges,
                    use_timestamp_for_verbalization=use_timestamp_for_verbalization,
                )
                context_texts_list.append([context_text])

                # Add the question timestamp to the question text if required
                question_with_time: Question = copy.deepcopy(question)
                if append_question_timestamp:
                    question_text: str = question["question"].strip()
                    timestamp: str = question["timestamp"].strip()
                    question_with_time["question"] = (
                        f"{question_text} (Date: {timestamp})"
                    )
                question_with_time_list.append(question_with_time)

            # Submit prompts
            batch_ids: list[str] = self.qa.submit_batch(
                questions=question_with_time_list,
                context_texts_list=context_texts_list,
            )
            utils.mkdir(batch_dir)
            utils.write_json(
                os.path.join(batch_dir, "batch_ids.json"),
                batch_ids
            )
            logger.info(f"Submitted batches {batch_ids}")

        elif batch_mode == "fetch":
            context_texts_list: list[list[str]] = []
            question_with_time_list: list[Question] = []
            for question, nodes, filtered_edges in zip(
                questions, nodes_list, filtered_edges_list
            ):
                # Format the subgraph into a context text
                context_text: str = self._verbalize_graph(
                    nodes=nodes,
                    edges=filtered_edges,
                    use_timestamp_for_verbalization=use_timestamp_for_verbalization,
                )
                context_texts_list.append([context_text])

                # Add the question timestamp to the question text if required
                question_with_time: Question = copy.deepcopy(question)
                if append_question_timestamp:
                    question_text: str = question["question"].strip()
                    timestamp: str = question["timestamp"].strip()
                    question_with_time["question"] = (
                        f"{question_text} (Date: {timestamp})"
                    )
                question_with_time_list.append(question_with_time)

            # Fetch and process the responses
            batch_ids: list[str] = utils.read_json(
                os.path.join(batch_dir, "batch_ids.json")
            )
            result_answers: list[QuestionWithAnswer] = self.qa.fetch_and_process_batch(
                questions=question_with_time_list,
                context_texts_list=context_texts_list,
                batch_ids=batch_ids
            )

            # Preserve intermediate results
            for (
                result_answer,
                anchor_propositions,
                nodes,
                edges,
                filtered_edges,
            ) in zip(
                result_answers,
                anchor_propositions_list,
                nodes_list,
                edges_list,
                filtered_edges_list,
            ):
                result_answer["anchor_propositions"] = anchor_propositions
                result_answer["nodes"] = nodes
                result_answer["edges"] = edges
                result_answer["filtered_edges"] = filtered_edges
        else:
            raise ValueError(
                f"Invalid batch_mode: {batch_mode}. "
                "Expected None, 'submit', or 'fetch'."
            )

        if batch_mode == "submit":
            return None

        return result_answers


    def _verbalize_graph(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        use_timestamp_for_verbalization: bool,
    ) -> str:
        """Verbalize graph nodes and index-linked edges."""

        # Define relation labels with specialized verbalizations
        # c.f., ProStruct-RAG specialized relation labels
        specialized_relation_labels: list[str] = [
            "updates",
            "contradicts",
            "supports",
        ]

        # Preserve the specialized relation order and append unknown relations
        relation_label_keys: list[str] = list(specialized_relation_labels)
        relation_label_key_to_relation_label: dict[str, str] = {
            relation_label: relation_label
            for relation_label in specialized_relation_labels
        }

        # Build outgoing and incoming relation maps for every node
        node_to_rel_to_dir_to_nodes: dict[
            int,
            dict[str, dict[str, list[int]]],
        ] = {}
        for node_i in range(len(nodes)):
            node_to_rel_to_dir_to_nodes[node_i] = {}

        for edge in edges:
            # Read the relation label without restricting its vocabulary
            relation_label: str = edge["relation"].strip()
            normalized_relation_label: str = relation_label.lower()

            # Normalize only the labels with specialized verbalizations
            if normalized_relation_label in specialized_relation_labels:
                relation_label_key: str = normalized_relation_label
            else:
                relation_label_key: str = relation_label

            # Preserve unknown relations in their first-seen order
            if relation_label_key not in relation_label_key_to_relation_label:
                relation_label_keys.append(relation_label_key)
                relation_label_key_to_relation_label[relation_label_key] = relation_label

            # Read the index-linked edge endpoints
            head_i: int = edge["head"]
            tail_i: int = edge["tail"]

            # Initialize the relation records only where they are needed
            for node_i in [head_i, tail_i]:
                if (
                    relation_label_key
                    not in node_to_rel_to_dir_to_nodes[node_i]
                ):
                    node_to_rel_to_dir_to_nodes[node_i][
                        relation_label_key
                    ] = {
                        "outgoing": [],
                        "incoming": [],
                    }

            # Record the directed relation from the head to the tail
            node_to_rel_to_dir_to_nodes[head_i][relation_label_key]["outgoing"].append(
                tail_i
            )
            node_to_rel_to_dir_to_nodes[tail_i][relation_label_key]["incoming"].append(
                head_i
            )

        # Verbalize the graph
        lines: list[str] = []

        lines.append("Structured Statements:")
        lines.append("")

        for node_i, node in enumerate(nodes):
            # Verbalize the proposition
            node_text: str = node["text"].strip()
            lines.append(f"[P{node_i+1}]")
            if use_timestamp_for_verbalization:
                node_timestamp: str = node["timestamp"].strip()
                lines.append(f"Date: {node_timestamp}")
            lines.append(f"Statement: {node_text}")

            # Verbalize the relations connected to the proposition
            relation_lines: list[str] = []

            for relation_label_key in relation_label_keys:
                relation_label_information: dict[str, list[int]] | None = (
                    node_to_rel_to_dir_to_nodes[node_i].get(
                        relation_label_key
                    )
                )
                if relation_label_information is None:
                    continue

                outgoing_node_indices: list[int] = relation_label_information["outgoing"]
                incoming_node_indices: list[int] = relation_label_information["incoming"]

                # Handle specialized relation labels differently
                if relation_label_key in specialized_relation_labels:
                    if relation_label_key == "updates":
                        passive_verb: str = "updated"
                    elif relation_label_key == "contradicts":
                        passive_verb: str = "contradicted"
                    else:
                        assert relation_label_key == "supports"
                        passive_verb: str = "supported"

                    if outgoing_node_indices:
                        if use_timestamp_for_verbalization:
                            targets: str = ", ".join(
                                f"P{target_i+1} "
                                f"({nodes[target_i]['timestamp']})"
                                for target_i in outgoing_node_indices
                            )
                            relation_lines.append(
                                f"- This statement {relation_label_key} the following "
                                f"earlier propositions: {targets}."
                            )
                        else:
                            targets: str = ", ".join(
                                f"P{target_i+1}"
                                for target_i in outgoing_node_indices
                            )
                            relation_lines.append(
                                f"- This statement {relation_label_key} the following "
                                f"propositions: {targets}."
                            )

                    if incoming_node_indices:
                        if use_timestamp_for_verbalization:
                            sources: str = ", ".join(
                                f"P{source_i+1} "
                                f"({nodes[source_i]['timestamp']})"
                                for source_i in incoming_node_indices
                            )
                            relation_lines.append(
                                f"- This statement is {passive_verb} by the "
                                f"following later propositions: {sources}."
                            )
                        else:
                            sources: str = ", ".join(
                                f"P{source_i+1}"
                                for source_i in incoming_node_indices
                            )
                            relation_lines.append(
                                f"- This statement is {passive_verb} by the "
                                f"following propositions: {sources}."
                            )

                    continue

                # Verbalize an unknown relation without inferring its semantics
                relation_label = relation_label_key_to_relation_label[relation_label_key]

                if outgoing_node_indices:
                    if use_timestamp_for_verbalization:
                        targets: str = ", ".join(
                            f"P{target_i+1} "
                            f"({nodes[target_i]['timestamp']})"
                            for target_i in outgoing_node_indices
                        )
                    else:
                        targets: str = ", ".join(
                            f"P{target_i+1}"
                            for target_i in outgoing_node_indices
                        )

                    relation_lines.append(
                        f'- This statement has the "{relation_label}" relation '
                        f"to the following earlier propositions: {targets}."
                    )

                if incoming_node_indices:
                    if use_timestamp_for_verbalization:
                        sources: str = ", ".join(
                            f"P{source_i+1} "
                            f"({nodes[source_i]['timestamp']})"
                            for source_i in incoming_node_indices
                        )
                    else:
                        sources: str = ", ".join(
                            f"P{source_i+1}"
                            for source_i in incoming_node_indices
                        )

                    relation_lines.append(
                        f'- The following later propositions have the '
                        f'"{relation_label}" relation to this statement: '
                        f"{sources}."
                    )

            if relation_lines:
                lines.append("Relations:")
                lines.extend(relation_lines)

            lines.append("")

        # Convert the graph into text
        text: str = "\n".join(lines).strip()

        return text


def _show_graph_statistics(graph: nx.DiGraph) -> None:
    # Count nodes and edges
    num_nodes: int = graph.number_of_nodes()
    num_edges: int = graph.number_of_edges()

    # Calculate graph density
    density: float = nx.density(graph)

    # Calculate in-degree and out-degree statistics
    in_degrees: dict[Any, int] = dict(graph.in_degree())
    out_degrees: dict[Any, int] = dict(graph.out_degree())
    avg_in: float = sum(in_degrees.values()) / num_nodes if num_nodes > 0 else 0
    avg_out: float = sum(out_degrees.values()) / num_nodes if num_nodes > 0 else 0
    max_in: int = max(in_degrees.values()) if num_nodes > 0 else 0
    max_out: int = max(out_degrees.values()) if num_nodes > 0 else 0

    # Count strongly and weakly connected components
    num_scc: int = nx.number_strongly_connected_components(graph)
    num_wcc: int = nx.number_weakly_connected_components(graph)

    # Organize graph statistics
    statistics: dict[str, Any] = {
        "nodes": num_nodes,
        "edges": num_edges,
        "density": density,
        "directed": graph.is_directed(),
        "avg_in_degree": avg_in,
        "avg_out_degree": avg_out,
        "max_in_degree": max_in,
        "max_out_degree": max_out,
        "num_strongly_connected_components": num_scc,
        "num_weakly_connected_components": num_wcc,
    }

    # Show every graph statistic
    for key, value in statistics.items():
        logger.info(f"{key}: {value}")

