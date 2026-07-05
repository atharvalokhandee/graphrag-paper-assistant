"""End-to-end ingestion: arXiv -> parse -> extract -> graph + vector store.

Usage:
    python src/ingest.py --query "hallucination reduction RAG" --max_papers 15
"""
import argparse

from arxiv_fetcher import fetch_papers
from pdf_parser import parse_pdf
from entity_extractor import extract_entities
from graph_builder import GraphBuilder
from vector_store import PaperVectorStore, chunk_text


def run_ingestion(query: str, max_papers: int, full_schema: bool = False):
    print(f"Fetching up to {max_papers} papers for query: '{query}'")
    papers = fetch_papers(query, max_papers=max_papers)
    print(f"Downloaded {len(papers)} papers.")

    graph_builder = GraphBuilder()
    graph_builder.setup_constraints()
    vector_store = PaperVectorStore()

    for i, paper in enumerate(papers, 1):
        print(f"\n[{i}/{len(papers)}] Processing: {paper.title}")

        try:
            parsed = parse_pdf(paper.pdf_path)
        except Exception as e:
            print(f"  ! PDF parse failed: {e} -- skipping")
            continue

        # Use abstract + intro + conclusion if detected, else fall back to first N chars
        text_for_extraction = "\n".join(
            parsed.sections.get(key, "") for key in ("abstract", "introduction", "conclusion", "limitations", "future work")
        ).strip() or parsed.full_text[:6000]

        try:
            entities = extract_entities(text_for_extraction, full_schema=full_schema)
        except Exception as e:
            print(f"  ! Entity extraction failed: {e} -- skipping graph write for this paper")
            entities = {"methods": [], "datasets": []}

        graph_builder.add_paper(
            arxiv_id=paper.arxiv_id,
            title=paper.title,
            abstract=paper.abstract,
            published=paper.published,
            authors=paper.authors,
            methods=entities.get("methods", []),
            datasets=entities.get("datasets", []),
        )
        print(f"  -> Graph: {len(entities.get('methods', []))} methods, {len(entities.get('datasets', []))} datasets")

        chunks = chunk_text(parsed.full_text)
        vector_store.add_paper_chunks(paper.arxiv_id, paper.title, chunks)
        print(f"  -> Vector store: {len(chunks)} chunks embedded")

    graph_builder.close()
    print("\nIngestion complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, required=True, help="arXiv search query")
    parser.add_argument("--max_papers", type=int, default=15)
    parser.add_argument("--full_schema", action="store_true", help="Extract Metric/Limitation/FutureWork too (phase 2)")
    args = parser.parse_args()

    run_ingestion(args.query, args.max_papers, args.full_schema)
