"""Fetches papers (metadata + PDF) from arXiv for a given search query."""
import os
import arxiv
from dataclasses import dataclass, field
from typing import List

from config import settings


@dataclass
class PaperRecord:
    arxiv_id: str
    title: str
    authors: List[str]
    abstract: str
    published: str
    pdf_path: str = ""
    categories: List[str] = field(default_factory=list)


def fetch_papers(query: str, max_papers: int = 15) -> List[PaperRecord]:
    """Search arXiv and download PDFs to data/papers/."""
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_papers,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    papers_dir = os.path.join(settings.data_dir, "papers")
    os.makedirs(papers_dir, exist_ok=True)

    records = []
    for result in client.results(search):
        arxiv_id = result.get_short_id()
        pdf_path = os.path.join(papers_dir, f"{arxiv_id.replace('/', '_')}.pdf")

        if not os.path.exists(pdf_path):
            result.download_pdf(dirpath=papers_dir, filename=os.path.basename(pdf_path))

        records.append(
            PaperRecord(
                arxiv_id=arxiv_id,
                title=result.title.strip(),
                authors=[a.name for a in result.authors],
                abstract=result.summary.strip().replace("\n", " "),
                published=str(result.published.date()),
                pdf_path=pdf_path,
                categories=result.categories,
            )
        )
    return records


if __name__ == "__main__":
    # Quick manual test: fetch a handful of papers and print titles
    papers = fetch_papers("hallucination reduction retrieval augmented generation", max_papers=5)
    for p in papers:
        print(f"- {p.title} ({p.arxiv_id}) -> {p.pdf_path}")
