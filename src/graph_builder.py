"""Writes extracted paper entities into Neo4j as a graph.

Schema (start here, phase 1):
  (:Paper {id, title, abstract, published})
  (:Author {name})
  (:Method {name})
  (:Dataset {name})

  (:Author)-[:AUTHORED]->(:Paper)
  (:Paper)-[:USES_METHOD]->(:Method)
  (:Paper)-[:EVALUATED_ON]->(:Dataset)

Phase 2 additions (once phase 1 works):
  (:Metric {name, value})
  (:Limitation {text})
  (:FutureWork {text})

  (:Paper)-[:REPORTS_METRIC]->(:Metric)
  (:Metric)-[:MEASURED_FOR]->(:Method)
  (:Paper)-[:HAS_LIMITATION]->(:Limitation)
  (:Paper)-[:SUGGESTS]->(:FutureWork)
"""
from neo4j import GraphDatabase
from config import settings


class GraphBuilder:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
        )

    def close(self):
        self.driver.close()

    def setup_constraints(self):
        """Run once. Ensures no duplicate nodes for the same entity name."""
        constraints = [
            "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT author_name IF NOT EXISTS FOR (a:Author) REQUIRE a.name IS UNIQUE",
            "CREATE CONSTRAINT method_name IF NOT EXISTS FOR (m:Method) REQUIRE m.name IS UNIQUE",
            "CREATE CONSTRAINT dataset_name IF NOT EXISTS FOR (d:Dataset) REQUIRE d.name IS UNIQUE",
        ]
        with self.driver.session() as session:
            for c in constraints:
                session.run(c)

    def add_paper(self, arxiv_id: str, title: str, abstract: str, published: str,
                  authors: list, methods: list, datasets: list):
        """Merge a paper and its relationships into the graph. Safe to re-run (idempotent)."""
        query = """
        MERGE (p:Paper {id: $arxiv_id})
        SET p.title = $title, p.abstract = $abstract, p.published = $published

        WITH p
        UNWIND $authors AS author_name
        MERGE (a:Author {name: author_name})
        MERGE (a)-[:AUTHORED]->(p)

        WITH p
        UNWIND $methods AS method_name
        MERGE (m:Method {name: method_name})
        MERGE (p)-[:USES_METHOD]->(m)

        WITH p
        UNWIND $datasets AS dataset_name
        MERGE (d:Dataset {name: dataset_name})
        MERGE (p)-[:EVALUATED_ON]->(d)
        """
        with self.driver.session() as session:
            session.run(
                query,
                arxiv_id=arxiv_id, title=title, abstract=abstract, published=published,
                authors=authors or [], methods=methods or [], datasets=datasets or [],
            )

    def papers_using_method(self, method_keyword: str):
        """Example query: find papers whose method name contains a keyword."""
        query = """
        MATCH (p:Paper)-[:USES_METHOD]->(m:Method)
        WHERE toLower(m.name) CONTAINS toLower($keyword)
        OPTIONAL MATCH (p)-[:EVALUATED_ON]->(d:Dataset)
        RETURN p.title AS title, p.id AS arxiv_id, m.name AS method,
               collect(DISTINCT d.name) AS datasets
        """
        with self.driver.session() as session:
            return [record.data() for record in session.run(query, keyword=method_keyword)]
        
    def search_by_keywords(self, keywords: list):
        """Search across method names, dataset names, AND paper titles for any of the
        given keywords. More robust than papers_using_method for open-ended questions
        where we don't know in advance which field the relevant term will match."""
        query = """
        MATCH (p:Paper)
        OPTIONAL MATCH (p)-[:USES_METHOD]->(m:Method)
        OPTIONAL MATCH (p)-[:EVALUATED_ON]->(d:Dataset)
        WITH p, collect(DISTINCT m.name) AS methods, collect(DISTINCT d.name) AS datasets
        WHERE any(kw IN $keywords WHERE
            toLower(p.title) CONTAINS toLower(kw)
            OR any(method IN methods WHERE toLower(method) CONTAINS toLower(kw))
            OR any(dataset IN datasets WHERE toLower(dataset) CONTAINS toLower(kw))
        )
        RETURN p.title AS title, p.id AS arxiv_id, methods, datasets
        """
        with self.driver.session() as session:
            return [record.data() for record in session.run(query, keywords=keywords)]

        
    def shared_datasets(self, paper_id_a: str, paper_id_b: str):
        """Example query: find datasets two papers have in common (useful for comparison)."""
        query = """
        MATCH (p1:Paper {id: $id_a})-[:EVALUATED_ON]->(d:Dataset)<-[:EVALUATED_ON]-(p2:Paper {id: $id_b})
        RETURN d.name AS shared_dataset
        """
        with self.driver.session() as session:
            return [record["shared_dataset"] for record in session.run(query, id_a=paper_id_a, id_b=paper_id_b)]


if __name__ == "__main__":
    # Manual sanity check
    gb = GraphBuilder()
    gb.setup_constraints()
    gb.add_paper(
        arxiv_id="2401.00001",
        title="Reducing Hallucination in RAG via Graph-Based Retrieval",
        abstract="We propose a graph-based retrieval method...",
        published="2024-01-01",
        authors=["A. Sharma", "B. Iyer"],
        methods=["graph-based retrieval"],
        datasets=["HotpotQA", "NaturalQuestions"],
    )
    print(gb.papers_using_method("graph"))
    gb.close()
