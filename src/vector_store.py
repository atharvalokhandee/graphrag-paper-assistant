"""Chroma-based vector store for semantic (chunk-level) search over paper text.

This handles the "what does this paper say about X" style queries, complementing
the graph's relational queries ("which papers use method X on dataset Y").
"""
import chromadb
from chromadb.utils import embedding_functions
from config import settings


class PaperVectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="paper_chunks",
            embedding_function=self.embedding_fn,
        )

    def add_paper_chunks(self, arxiv_id: str, title: str, chunks: list):
        """chunks: list of text strings (e.g. paragraphs or ~500-token windows)."""
        ids = [f"{arxiv_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"arxiv_id": arxiv_id, "title": title, "chunk_index": i} for i in range(len(chunks))]
        self.collection.add(documents=chunks, ids=ids, metadatas=metadatas)

    def search(self, query: str, top_k: int = 5):
        results = self.collection.query(query_texts=[query], n_results=top_k)
        matches = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            matches.append({"text": doc, "metadata": meta, "distance": dist})
        return matches


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list:
    """Simple fixed-size chunking with overlap. Good enough to start;
    swap for a semantic/section-aware chunker later if retrieval quality needs it."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return [c for c in chunks if c.strip()]


if __name__ == "__main__":
    store = PaperVectorStore()
    sample_chunks = chunk_text(
        "Graph-based retrieval reduces hallucination by grounding generation in "
        "explicit entity relationships rather than relying purely on dense vector similarity. "
        * 10
    )
    store.add_paper_chunks("2401.00001", "Test Paper", sample_chunks)
    print(store.search("how does graph retrieval reduce hallucination"))
