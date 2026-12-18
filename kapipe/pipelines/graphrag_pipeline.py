from __future__ import annotations

import logging
import os
from typing import Any

import networkx as nx
from tqdm import tqdm

from .. import utils
from ..chunking.base import BaseChunker
from ..community_clustering.base import BaseCommunityClusterer
from ..datatypes import (
    CandidateEntitiesForDocument,
    CommunityRecord,
    Document,
    EntityPage,
    Passage,
    Question,
    QuestionWithAnswer,
)
from ..docre.base import BaseDocRE
from ..ed_reranking.base import BaseEDReranker
from ..ed_retrieval.base import BaseEDRetriever
from ..entity_graph_construction.base import BaseEntityGraphConstructor
from ..ner.base import BaseNER
from ..passage_retrieval.base import BasePassageRetriever
from ..qa.base import BaseQA
from ..report_generation.base import BaseReportGenerator


logger: logging.Logger = logging.getLogger(__name__)


class GraphRAGPipeline:
    """Pipeline for running the full GraphRAG workflow or one component."""

    def __init__(
        self,
        ner: BaseNER,
        ed_retrieval: BaseEDRetriever,
        ed_reranking: BaseEDReranker,
        docre: BaseDocRE,
        entity_graph_construction: BaseEntityGraphConstructor,
        community_clustering: BaseCommunityClusterer,
        report_generation: BaseReportGenerator,
        chunker: BaseChunker,
        passage_retrieval: BasePassageRetriever,
        qa: BaseQA,
    ) -> None:

        self.ner: BaseNER = ner
        self.ed_retrieval: BaseEDRetriever = ed_retrieval
        self.ed_reranking: BaseEDReranker = ed_reranking
        self.docre: BaseDocRE = docre
        self.entity_graph_construction: BaseEntityGraphConstructor = (
            entity_graph_construction
        )
        self.community_clustering: BaseCommunityClusterer = (
            community_clustering
        )
        self.report_generation: BaseReportGenerator = report_generation
        self.chunker: BaseChunker = chunker
        self.passage_retrieval: BasePassageRetriever = passage_retrieval
        self.qa: BaseQA = qa

    ####################
    # Indexing
    ####################

    def make_index(
        self,
        # Input
        documents: list[Document],
        # Output directory
        index_dir: str,
        # Component-specific arguments
        retrieval_size: int,
        window_size: int,
        entity_dict: list[EntityPage] | None = None,
        additional_triples: list[dict[str, Any]] | None = None,
        node_attr_keys: tuple[str, ...] = ("name", "entity_type", "description"),
        edge_attr_keys: tuple[str, ...] = ("relation",),
        passage_retrieval_indexing_kwargs: dict[str, Any] | None = None,
        # Target component
        target_component: str | None = None,
        # Batch API
        batch_mode: str | None = None,
        batch_dir: str | None = None,
    ) -> None:
        """Build the full index or run one selected indexing component."""

        # Use empty mappings when optional mappings are omitted
        if passage_retrieval_indexing_kwargs is None:
            passage_retrieval_indexing_kwargs = {}

        # Validate the target component
        valid_target_components: list[str] = [
            "ner",
            "ed_retrieval",
            "ed_reranking",
            "docre",
            "entity_graph_construction",
            "community_clustering",
            "report_generation",
            "chunking",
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

        # Store the keys for the current target documents
        target_doc_keys: set[str] = {
            document["doc_key"]
            for document in documents
        }

        ##############################
        # [Step 1a] NER
        ##############################

        # Extract entity mentions from the input documents
        if target_component is None or target_component == "ner":
            # Apply the NER component to the documents
            if batch_mode is None:
                new_documents_with_mentions: list[Document] = []
                for document in tqdm(documents, desc="Extracting entity mentions"):
                    new_documents_with_mentions.append(
                        self.ner.extract(document=document)
                    )

            elif batch_mode == "submit":
                # Submit prompts
                batch_ids: list[str] = self.ner.submit_batch(documents=documents)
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
                new_documents_with_mentions: list[Document] = (
                    self.ner.fetch_and_process_batch(
                        documents=documents,
                        batch_ids=batch_ids,
                    )
                )

            else:
                raise ValueError(
                    f"Invalid batch_mode: {batch_mode}. "
                    "Expected None, 'submit', or 'fetch'."
                )

            if batch_mode != "submit":
                # Check if there are existing documents (with mentions)
                # and read them if available.
                output_documents_with_mentions_path: str = os.path.join(
                    index_dir, "documents_with_mentions.json"
                )
                if os.path.exists(output_documents_with_mentions_path):
                    existing_documents_with_mentions: list[Document] = (
                        utils.read_json(output_documents_with_mentions_path)
                    )
                else:
                    existing_documents_with_mentions = []

                # Save documents with extracted mentions
                utils.write_json(
                    output_documents_with_mentions_path,
                    existing_documents_with_mentions + new_documents_with_mentions,
                )

        ##############################
        # [Step 1b] ED-Retrieval
        ##############################

        # Retrieve candidate entities for the extracted mentions
        if target_component is None or target_component == "ed_retrieval":
            # Load inputs for standalone execution
            if target_component is not None:
                _documents_with_mentions: list[Document] = utils.read_json(
                    os.path.join(index_dir, "documents_with_mentions.json")
                )

                # Split the documents (with mentions) into new and existing
                # based on the target document keys.
                new_documents_with_mentions: list[Document] = [
                    document
                    for document in _documents_with_mentions
                    if document["doc_key"] in target_doc_keys
                ]
                existing_documents_with_mentions: list[Document] = [
                    document
                    for document in _documents_with_mentions
                    if document["doc_key"] not in target_doc_keys
                ]

            # Retrieve candidate entities document by document
            new_documents_with_candidates: list[Document] = []
            new_candidate_entities: list[CandidateEntitiesForDocument] = []
            for document in tqdm(
                new_documents_with_mentions, desc="Retrieving candidate entities"
            ):
                document_with_candidates: Document
                candidate_entities_for_doc: CandidateEntitiesForDocument
                document_with_candidates, candidate_entities_for_doc = (
                    self.ed_retrieval.search(
                        document=document,
                        retrieval_size=retrieval_size,
                    )
                )
                new_documents_with_candidates.append(document_with_candidates)
                new_candidate_entities.append(candidate_entities_for_doc)

            # Check if there are existing documents (with candidates)
            # and candidate entities and read them if available.
            output_documents_with_candidates_path: str = os.path.join(
                index_dir, "documents_with_candidates.json"
            )
            output_candidate_entities_path: str = os.path.join(
                index_dir, "candidate_entities.json"
            )
            if os.path.exists(output_documents_with_candidates_path):
                existing_documents_with_candidates: list[Document] = (
                    utils.read_json(output_documents_with_candidates_path)
                )
            else:
                existing_documents_with_candidates = []
            if os.path.exists(output_candidate_entities_path):
                existing_candidate_entities: list[CandidateEntitiesForDocument] = (
                    utils.read_json(output_candidate_entities_path)
                )
            else:
                existing_candidate_entities = []

            # Save documents and candidate entities for reranking
            utils.write_json(
                output_documents_with_candidates_path,
                existing_documents_with_candidates + new_documents_with_candidates,
            )
            utils.write_json(
                output_candidate_entities_path,
                existing_candidate_entities + new_candidate_entities,
            )

        ##############################
        # [Step 1c] ED-Reranking
        ##############################

        # Rerank candidate entities for the extracted mentions
        if target_component is None or target_component == "ed_reranking":
            # Load inputs for standalone execution
            if target_component is not None:
                _documents_with_candidates: list[Document] = utils.read_json(
                    os.path.join(index_dir, "documents_with_candidates.json")
                )
                _candidate_entities: list[CandidateEntitiesForDocument] = (
                    utils.read_json(
                        os.path.join(index_dir, "candidate_entities.json")
                    )
                )

                # Split documents (with candidates) and candidate entities
                # into new and existing based on the target document keys
                new_documents_with_candidates: list[Document] = [
                    document
                    for document in _documents_with_candidates
                    if document["doc_key"] in target_doc_keys
                ]
                existing_documents_with_candidates: list[Document] = [
                    document
                    for document in _documents_with_candidates
                    if document["doc_key"] not in target_doc_keys
                ]
                new_candidate_entities: list[CandidateEntitiesForDocument] = [
                    candidate_entities_for_doc
                    for candidate_entities_for_doc in _candidate_entities
                    if candidate_entities_for_doc["doc_key"] in target_doc_keys
                ]
                existing_candidate_entities: list[CandidateEntitiesForDocument] = [
                    candidate_entities_for_doc
                    for candidate_entities_for_doc in _candidate_entities
                    if candidate_entities_for_doc["doc_key"] not in target_doc_keys
                ]

            # Validate that documents and candidate entities remain aligned
            document_keys: list[str] = [
                document["doc_key"]
                for document in new_documents_with_candidates
            ]
            candidate_entity_keys: list[str] = [
                candidate_entities_for_doc["doc_key"]
                for candidate_entities_for_doc in new_candidate_entities
            ]
            if document_keys != candidate_entity_keys:
                raise ValueError(
                    "Documents and candidate entities are not aligned: "
                    f"{document_keys} != {candidate_entity_keys}"
                )

            # Apply the ED-Reranking component to the documents
            if batch_mode is None:
                new_documents_with_entities: list[Document] = []
                for document, candidate_entities_for_doc in tqdm(
                    zip(
                        new_documents_with_candidates,
                        new_candidate_entities
                    ),
                    total=len(new_documents_with_candidates),
                    desc="Reranking candidate entities",
                ):
                    new_documents_with_entities.append(
                        self.ed_reranking.rerank(
                            document=document,
                            candidate_entities_for_doc=candidate_entities_for_doc,
                        )
                    )

            elif batch_mode == "submit":
                # Submit prompts
                batch_ids: list[str] = self.ed_reranking.submit_batch(
                    documents=new_documents_with_candidates,
                    candidate_entities=new_candidate_entities,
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
                new_documents_with_entities: list[Document] = (
                    self.ed_reranking.fetch_and_process_batch(
                        documents=new_documents_with_candidates,
                        candidate_entities=new_candidate_entities,
                        batch_ids=batch_ids,
                    )
                )

            else:
                raise ValueError(
                    f"Invalid batch_mode: {batch_mode}. "
                    "Expected None, 'submit', or 'fetch'."
                )

            if batch_mode != "submit":
                # Check if there are existing documents (with entities) and
                # read them if available.
                output_documents_with_entities_path: str = os.path.join(
                    index_dir, "documents_with_entities.json"
                )
                if os.path.exists(output_documents_with_entities_path):
                    existing_documents_with_entities: list[Document] = (
                        utils.read_json(output_documents_with_entities_path)
                    )
                else:
                    existing_documents_with_entities = []

                # Save documents with disambiguated entities
                utils.write_json(
                    output_documents_with_entities_path,
                    existing_documents_with_entities + new_documents_with_entities,
                )

        ##############################
        # [Step 1d] DocRE
        ##############################

        # Extract document-level relations
        if target_component is None or target_component == "docre":
            # Load inputs for standalone execution
            if target_component is not None:
                _documents_with_entities: list[Document] = utils.read_json(
                    os.path.join(index_dir, "documents_with_entities.json")
                )

                # Split the documents (with entities) into new and existing
                # based on the target document keys.
                new_documents_with_entities: list[Document] = [
                    document
                    for document in _documents_with_entities
                    if document["doc_key"] in target_doc_keys
                ]
                existing_documents_with_triples: list[Document] = [
                    document
                    for document in _documents_with_entities
                    if document["doc_key"] not in target_doc_keys
                ]

            # Apply the DocRE component to the documents
            if batch_mode is None:
                new_documents_with_triples: list[Document] = []
                for document in tqdm(
                    new_documents_with_entities,
                    desc="Extracting triples",
                ):
                    new_documents_with_triples.append(
                        self.docre.extract(document=document)
                    )

            elif batch_mode == "submit":
                # Submit prompts
                batch_ids: list[str] = self.docre.submit_batch(
                    documents=new_documents_with_entities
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
                new_documents_with_triples: list[Document] = (
                    self.docre.fetch_and_process_batch(
                        documents=new_documents_with_entities,
                        batch_ids=batch_ids,
                    )
                )

            else:
                raise ValueError(
                    f"Invalid batch_mode: {batch_mode}. "
                    "Expected None, 'submit', or 'fetch'."
                )

            if batch_mode != "submit":
                # Check if there are existing documents with triples
                # and read them if available.
                output_documents_with_triples_path: str = os.path.join(
                    index_dir, "documents_with_triples.json"
                )
                if os.path.exists(output_documents_with_triples_path):
                    existing_documents_with_triples: list[Document] = (
                        utils.read_json(output_documents_with_triples_path)
                    )
                else:
                    existing_documents_with_triples = []

                # Save documents with extracted triples
                utils.write_json(
                    output_documents_with_triples_path,
                    existing_documents_with_triples + new_documents_with_triples,
                )

        ######################################
        # [Step 2] Entity Graph Construction
        ######################################

        # Construct the entity graph
        if (
            target_component is None
            or target_component == "entity_graph_construction"
        ):
            # Load inputs for standalone graph construction
            if target_component is not None:
                documents_with_triples: list[Document] = utils.read_json(
                    os.path.join(index_dir, "documents_with_triples.json")
                )
            else:
                documents_with_triples = existing_documents_with_triples + new_documents_with_triples

            # Construct the entity graph from the extracted triples
            graph: nx.MultiDiGraph = (
                self.entity_graph_construction.construct_entity_graph(
                    documents=documents_with_triples,
                    entity_dict=entity_dict,
                    additional_triples=additional_triples,
                )
            )

            # Save the entity graph
            nx.write_graphml(graph, os.path.join(index_dir, "graph.graphml"))

        #################################
        # [Step 3] Community Clustering
        #################################

        # Cluster the entity graph into communities
        if (
            target_component is None
            or target_component == "community_clustering"
        ):
            # Load inputs for standalone execution
            if target_component is not None:
                graph: nx.DiGraph | nx.MultiDiGraph = nx.read_graphml(
                    os.path.join(index_dir, "graph.graphml")
                )

            # Cluster graph communities
            communities: list[CommunityRecord] = (
                self.community_clustering.cluster_communities(graph=graph)
            )

            # Save community records
            utils.write_json(
                os.path.join(index_dir, "communities.json"),
                communities,
            )

        ##############################
        # [Step 4] Report Generation
        ##############################

        # Generate textual reports from graph communities
        if target_component is None or target_component == "report_generation":
            # Load inputs for standalone execution
            if target_component is not None:
                graph: nx.DiGraph | nx.MultiDiGraph = nx.read_graphml(
                    os.path.join(index_dir, "graph.graphml")
                )
                communities: list[CommunityRecord] = utils.read_json(
                    os.path.join(index_dir, "communities.json")
                )

            # Generate community reports
            reports: list[Passage] = (
                self.report_generation.generate_community_reports(
                    graph=graph,
                    communities=communities,
                    node_attr_keys=node_attr_keys,
                    edge_attr_keys=edge_attr_keys,
                )
            )

            # Save community reports
            utils.write_jsonl(os.path.join(index_dir, "reports.jsonl"), reports)

        #####################
        # [Step 5] Chunking
        #####################

        # Split the community reports into retrieval units
        if target_component is None or target_component == "chunking":
            # Load inputs for standalone execution
            if target_component is not None:
                reports: list[Passage] = utils.read_jsonl(
                    os.path.join(index_dir, "reports.jsonl")
                )

            # Split each report into smaller chunks
            chunked_reports: list[Passage] = []
            for report in tqdm(reports, desc="Chunking reports"):
                chunked_reports.extend(
                    self.chunker.split_passage_to_chunked_passages(
                        passage=report,
                        window_size=window_size,
                    )
                )

            # Save chunked reports
            utils.write_jsonl(
                os.path.join(index_dir, "chunked_reports.jsonl"),
                chunked_reports,
            )

        ########################################
        # [Step 6a] Passage Retrieval (Indexing)
        ########################################

        # Build the passage retrieval index
        if (
            target_component is None
            or target_component == "passage_retrieval_indexing"
        ):
            # Load inputs for standalone execution
            if target_component is not None:
                chunked_reports: list[Passage] = utils.read_jsonl(
                    os.path.join(index_dir, "chunked_reports.jsonl")
                )

            # Build index
            passage_retrieval_index_dir: str = os.path.join(
                index_dir,
                "passage_retrieval_index",
            )
            self.passage_retrieval.make_index(
                passages=chunked_reports,
                index_dir=passage_retrieval_index_dir,
                **passage_retrieval_indexing_kwargs,
            )

    ####################
    # Inference
    ####################

    def load_index(self, index_dir: str) -> None:
        """Load all indices required for inference."""
        self.passage_retrieval.load_index(
            index_dir=os.path.join(index_dir, "passage_retrieval_index"),
        )

    def infer(
        self,
        # Input
        questions: list[Question],
        # Component-specific parameters
        top_k: int,
        # Batch API
        batch_mode: str | None = None,
        batch_dir: str | None = None,
    ) -> list[QuestionWithAnswer] | None:
        """Run all inference components and answer the questions."""

        # Retrieve passages for each question
        retrieved_chunked_reports_list: list[list[Passage]] = []
        for question in tqdm(questions, desc="Answering questions"):

            ######################################
            # [Step 6b] Passage Retrieval (Search)
            ######################################

            # Search top-k chunked reports for the question
            retrieved_chunked_reports: list[Passage] = self.passage_retrieval.search(
                queries=[question["question"]],
                top_k=top_k,
            )[0]
            retrieved_chunked_reports_list.append(retrieved_chunked_reports)

        ###############################
        # [Step 7] Answer Generation
        ###############################

        if batch_mode is None:
            result_answers: list[QuestionWithAnswer] = []
            for question, retrieved_chunked_reports in zip(
                questions,
                retrieved_chunked_reports_list,
            ):
                # Format the retrieved chunked reports into context texts
                context_texts: list[str] = [
                    utils.create_text_from_passage(passage=p, sep=" : ")
                    for p in retrieved_chunked_reports
                ]

                # Generate the final answer
                result_answer: QuestionWithAnswer = self.qa.answer(
                    question=question,
                    context_texts=context_texts,
                )

                # Preserve intermediate results
                result_answer["passages"] = retrieved_chunked_reports

                result_answers.append(result_answer)

        elif batch_mode == "submit":
            # Format the retrieved chunked reports into context texts
            context_texts_list: list[list[str]] = []
            for retrieved_chunked_reports in retrieved_chunked_reports_list:
                context_texts: list[str] = [
                    utils.create_text_from_passage(passage=p, sep=" : ")
                    for p in retrieved_chunked_reports
                ]
                context_texts_list.append(context_texts)

            # Submit prompts
            batch_ids: list[str] = self.qa.submit_batch(
                questions=questions,
                context_texts_list=context_texts_list,
            )
            utils.mkdir(batch_dir)
            utils.write_json(
                os.path.join(batch_dir, "batch_ids.json"),
                batch_ids,
            )
            logger.info(f"Submitted batches {batch_ids}")

        elif batch_mode == "fetch":
            # Format the retrieved chunked reports into context texts
            context_texts_list: list[list[str]] = []
            for retrieved_chunked_reports in retrieved_chunked_reports_list:
                context_texts: list[str] = [
                    utils.create_text_from_passage(passage=p, sep=" : ")
                    for p in retrieved_chunked_reports
                ]
                context_texts_list.append(context_texts)

            # Fetch and process the responses
            batch_ids: list[str] = utils.read_json(
                os.path.join(batch_dir, "batch_ids.json")
            )
            result_answers: list[QuestionWithAnswer] = self.qa.fetch_and_process_batch(
                questions=questions,
                context_texts_list=context_texts_list,
                batch_ids=batch_ids,
            )

            # Preserve intermediate results
            for result_answer, retrieved_chunked_reports in zip(
                result_answers, retrieved_chunked_reports_list
            ):
                result_answer["passages"] = retrieved_chunked_reports

        else:
            raise ValueError(
                f"Invalid batch_mode: {batch_mode}. "
                "Expected None, 'submit', or 'fetch'."
            )

        if batch_mode == "submit":
            return None

        return result_answers
