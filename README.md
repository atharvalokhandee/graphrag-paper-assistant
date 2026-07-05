# GraphRAG Research Paper Assistant

Converts AI/ML research papers into a knowledge graph (Paper → Author → Method → Dataset → Metric →
Limitation → Future Work) and answers questions by combining vector retrieval with Cypher-based
graph queries.

## Suggested starter topic
Pick ONE narrow topic for your first 15-20 papers so extraction quality stays high. Recommended,
since it connects to your existing Hallucination Detector project:

> "Hallucination reduction in Retrieval-Augmented Generation"

arXiv search query to start with: `abs:hallucination AND abs:retrieval AND abs:language model`

## Architecture

```
arXiv API / PDF upload
        |
        v
   pdf_parser.py  --------> raw text + sections per paper
        |
        v
entity_extractor.py -------> LLM extracts structured JSON:
        |                    {paper, authors, methods, datasets,
        |                     metrics, limitations, future_work}
        v
  graph_builder.py ---------> writes nodes + relationships to Neo4j
        |
        v
  vector_store.py ----------> embeds text chunks into Chroma (for semantic search)
        |
        v
retrieval_router.py --------> classifies query -> graph query / vector query / hybrid
        |
        v
      app.py ----------------> Streamlit UI: search, graph view, comparison table
```

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Spin up a free Neo4j AuraDB instance: https://neo4j.com/cloud/aura-free/
   Copy the connection URI, username, password into `.env` (see `.env.example`).

3. Get a free Groq API key (fast Llama inference) for extraction + generation:
   https://console.groq.com — or run Ollama locally if you want zero API cost.

4. Run the pipeline for your first batch of papers:
   ```bash
   python src/ingest.py --query "hallucination reduction RAG" --max_papers 15
   ```

5. Launch the app:
   ```bash
   streamlit run src/app.py
   ```

## Build order (recommended)
1. `pdf_parser.py` — get clean text out of a few papers first, print it, sanity check
2. `entity_extractor.py` — extract just Paper → Author → Method → Dataset (4 node types) on
   ONE paper, inspect the JSON manually before scaling up
3. `graph_builder.py` — push that JSON into Neo4j, check it in Neo4j Browser
4. Repeat extraction across all papers, then add Metric/Limitation/Future Work node types
5. `vector_store.py` + `retrieval_router.py` — hybrid retrieval
6. `app.py` — UI last, once the pipeline works end-to-end from the command line

## Resume bullet (once built)
"Developed a GraphRAG research assistant that converts AI papers into a citation and concept
knowledge graph, combining vector retrieval with Cypher-based graph queries for paper comparison,
method discovery, and evidence-backed summarization."
