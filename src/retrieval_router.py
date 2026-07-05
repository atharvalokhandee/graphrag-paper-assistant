"""Routes a user query to graph traversal, vector search, or both -- then
synthesizes an answer. This is the most 'resume-worthy' piece of the project:
it demonstrates you understand WHEN graph retrieval beats vector retrieval.

Heuristic used here: ask the LLM to classify intent. You can start even
simpler with keyword rules (e.g. "which papers use/compare/evaluate" -> graph)
and only add the LLM classifier once the rule-based version feels limiting.
"""
import json
from groq import Groq

from config import settings
from graph_builder import GraphBuilder
from vector_store import PaperVectorStore

client = Groq(api_key=settings.groq_api_key)

ROUTER_PROMPT = """Classify the following research question into one of:
- "graph": asks about relationships between papers/methods/datasets (e.g. "which papers use X on dataset Y", "compare methods A and B")
- "semantic": asks about content/explanation within papers (e.g. "what does this paper say about X", "explain how Y works")
- "hybrid": needs both -- relational lookup AND content explanation

Question: {question}

Respond with only one word: graph, semantic, or hybrid."""


def classify_query(question: str) -> str:
    response = client.chat.completions.create(
        model=settings.generation_model,
        messages=[{"role": "user", "content": ROUTER_PROMPT.format(question=question)}],
        temperature=0,
    )
    label = response.choices[0].message.content.strip().lower()
    return label if label in ("graph", "semantic", "hybrid") else "hybrid"

STOPWORDS = {
    "which", "what", "who", "how", "does", "do", "is", "are", "the", "a", "an",
    "papers", "paper", "use", "uses", "using", "used", "to", "for", "of", "in",
    "on", "with", "and", "or", "that", "this", "reduce", "reducing", "mitigate",
    "mitigating", "methods", "method",
}


def _extract_keywords(question: str) -> list:
    """Pull out meaningful terms from the question, dropping generic stopwords
    so the graph search isn't misled by common words like 'reduce' or 'papers'."""
    words = [w.strip("?.,!").lower() for w in question.split()]
    keywords = [w for w in words if w and w not in STOPWORDS]
    return keywords or words  # fall back to everything if filtering removed all terms

def answer_question(question: str, graph_builder: GraphBuilder, vector_store: PaperVectorStore) -> dict:
    route = classify_query(question)

    graph_results, semantic_results = [], []

    if route in ("graph", "hybrid"):
        keywords = _extract_keywords(question)
        graph_results = graph_builder.search_by_keywords(keywords)

    if route in ("semantic", "hybrid"):
        semantic_results = vector_store.search(question, top_k=5)

    context = _build_context(graph_results, semantic_results)
    answer = _synthesize_answer(question, context)

    return {
        "route": route,
        "graph_results": graph_results,
        "semantic_results": semantic_results,
        "answer": answer,
    }


def _build_context(graph_results, semantic_results) -> str:
    parts = []
    if graph_results:
        parts.append("Graph facts:\n" + json.dumps(graph_results, indent=2))
    if semantic_results:
        snippet_text = "\n---\n".join(r["text"][:400] for r in semantic_results)
        parts.append("Relevant text snippets:\n" + snippet_text)
    return "\n\n".join(parts) if parts else "(no results found)"


def _synthesize_answer(question: str, context: str) -> str:
    prompt = f"""Answer the question using ONLY the evidence below. Cite paper titles/IDs where relevant.
If the evidence doesn't answer the question, say so plainly.

Question: {question}

Evidence:
{context}

Answer:"""
    response = client.chat.completions.create(
        model=settings.generation_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content
