from __future__ import annotations

import logging
from typing import Any

import networkx as nx
from neo4j import GraphDatabase, Driver, Query, Record, Result, Session
# from neo4j import basic_auth
from tqdm import tqdm


logger: logging.Logger = logging.getLogger(__name__)


class Neo4jConnection:
    def __init__(self, uri: str, user: str, password: str) -> None:
        self.driver: Driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def run_query(
        self,
        query: str | Query,
        parameters: dict[str, Any] | None = None
    ) -> list[Record]:
        session: Session
        with self.driver.session() as session:
            result: Result = session.run(query, parameters)
            return [record for record in result]

    def remove_all(self) -> None:
        query: str = "MATCH (n) DETACH DELETE n"
        self.run_query(query=query, parameters=None)

    def get_entities(self) -> list[Record]:
        query: str = "MATCH (n) RETURN n"
        return self.run_query(query=query, parameters=None)
    
    def add_entity(
        self,
        entity_id: str,
        entity_type: str,
        name: str,
        description: str,
        doc_key_list: str | list[str],
        community_id: str | int,
        community_level: int
    ) -> None:
        query: str = f"MERGE (n:{entity_type} {{ entity_id: $entity_id, name: $name, description: $description, doc_key_list: $doc_key_list, community_id: $community_id, community_level: $community_level }}) RETURN n"
        self.run_query(
            query=query,
            parameters={
                "entity_id": entity_id,
                "name": name,
                "description": description,
                "doc_key_list": doc_key_list,
                "community_id": community_id,
                "community_level": community_level
            }
        )

    def add_relation(
        self,
        head_id: str,
        tail_id: str,
        relation: str,
        doc_key_list: str | list[str]
    ) -> None:
        query: str = f"""
        MATCH (e1 {{ entity_id: $head_id }})
        MATCH (e2 {{ entity_id: $tail_id }})
        MERGE (e1)-[r:{relation} {{ doc_key_list: $doc_key_list }}]->(e2)
        RETURN e1,e2,r
        """
        #print(query)
        self.run_query(
            query=query,
            parameters={
                "head_id": head_id,
                "tail_id": tail_id,
                "doc_key_list": doc_key_list
            }
        )


def export_nx_to_neo4j(
    graph: nx.Graph,
    uri: str,
    user: str,
    password: str
) -> None:
    conn: Neo4jConnection = Neo4jConnection(uri=uri, user=user, password=password)

    for node, prop in tqdm(graph.nodes(data=True)):
        entity_id: str = prop["entity_id"]
        entity_type: str = prop["entity_type"]
        name: str = prop["name"]
        desc: str = prop["description"]
        doc_key_list: str | list[str] = prop["doc_key_list"]
        community_id: str | int = prop["community_id"]
        community_level: int = prop["community_level"]
        conn.add_entity(
            entity_id=entity_id,
            entity_type=entity_type,
            name=name,
            description=desc,
            doc_key_list=doc_key_list,
            community_id=community_id,
            community_level=community_level
        )

    for h, t, prop in tqdm(graph.edges(data=True)):
        h_id: str = graph.nodes[h]["entity_id"]
        t_id: str = graph.nodes[t]["entity_id"]
        relation: str = prop["relation"]
        doc_key_list = prop["doc_key_list"]
        conn.add_relation(
            head_id=h_id,
            tail_id=t_id,
            relation=relation,
            doc_key_list=doc_key_list
        )

    conn.close()

 