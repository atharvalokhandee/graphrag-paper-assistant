# GraphRAG Research Paper Assistant

Converts AI/ML research papers into a knowledge graph (Paper → Author → Method → Dataset) and
answers questions by combining vector retrieval with Cypher-based graph queries — instead of
relying on vector similarity alone, which struggles with relational questions like *"which papers
use method X on dataset Y?"*

## Demo

**Query:** "Which papers use graph-based retrieval for hallucination reduction?"

The system correctly isolates the one relevant paper out of 10 hallucination-related papers in
the graph, rather than returning every paper that merely mentions "hallucination":

> *"The only paper in the provided evidence that explicitly employs graph-based retrieval as a
> method for reducing hallucinations is: **'Reducing Hallucination in RAG via Graph-Based
> Retrieval'** (arXiv ID 2401.00001) — methods list includes 'graph-based retrieval'."*

![Query answer and graph matches table](docs/screenshots/query_answer.png)

**Interactive graph exploration** — filtering by method keyword (e.g. "voting") renders the
connected papers, methods, and datasets as a live network:

![Graph visualization for ensemble voting paper](docs/screenshots/graph_visualization.png)

## Architecture

```
arXiv API / PDF upload
        |
        v
   pdf_parser.py  --------> raw text + sections per paper
        |
        v
entity_extractor.py -------> LLM extracts structured JSON:
        |                    {paper, authors, methods, datasets}
        v
  graph_builder.py ---------> writes nodes + relationships to Neo4j
        |
        v
  vector_store.py ----------> embeds text chunks into Chroma (for semantic search)
        |
        v
retrieval_router.py --------> classifies query -> graph query / vector query / hybrid
        |                    -> extracts keywords, searches graph + vectors
        |                    -> LLM synthesizes final answer from retrieved evidence
        v
      app.py ----------------> Streamlit UI: search, graph view, comparison table
```

**Why hybrid retrieval matters here:** a question like "which papers use X" is fundamentally
relational — pure vector similarity search would surface papers that *talk about* X semantically
without necessarily *using* X as a method. Graph traversal answers the relational part precisely;
vector search fills in the "what does this paper actually say" part. The router classifies each
question and combines both signals before final LLM synthesis.

## LLM provider: cloud or local

The extraction and generation steps run through a provider-agnostic client
(`src/llm_client.py`) that supports two backends, switchable via one env var:

- **Groq** (`LLM_PROVIDER=groq`) — cloud-hosted, fast inference, used for the main pipeline
- **LM Studio** (`LLM_PROVIDER=lmstudio`) — runs a Llama 3.1 8B model fully locally via LM
  Studio's OpenAI-compatible local server, no API key or internet connection required

Both use the standard `openai` Python SDK — Groq exposes an OpenAI-compatible endpoint too, so
switching providers is a one-line env var change with no code changes elsewhere. This was
validated by running identical extraction prompts through both backends and comparing output:
the local 8B model matched the larger cloud model's extraction exactly (same authors, methods,
and datasets) on test papers, confirming the pipeline degrades gracefully to a free, private,
offline setup when needed.

To use LM Studio: download it from https://lmstudio.ai, load a Llama 3.1 8B Instruct GGUF model
(Q4_K_M quantization), start its local server, then set in `.env`:
```
LLM_PROVIDER=lmstudio
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LMSTUDIO_MODEL=meta-llama-3.1-8b-instruct
```

## Running with Docker

The Streamlit app + Python backend can run in a container; Neo4j (AuraDB) and LM Studio stay
external -- AuraDB is already cloud-hosted, and LM Studio is a host-machine GUI app that can't
run inside a container.

```bash
docker compose up --build
```

Then open http://localhost:8501.

**If using LM Studio as your LLM provider:** make sure it's running on your host machine first
(`localhost:1234`). The container reaches it via Docker's `host.docker.internal` DNS name
(configured automatically in `docker-compose.yml`) -- from inside a container, `localhost` refers
to the container itself, not your host machine, so this indirection is necessary.

Ingested data (downloaded PDFs, Chroma vector store) persists in `./data` on your host machine via
a mounted volume, so it survives container rebuilds/restarts.

## Setup (without Docker)

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip3 install -r requirements.txt
   ```

2. Spin up a free Neo4j AuraDB instance: https://neo4j.com/cloud/aura-free/
   Copy the connection URI, username, password into `.env` (see `.env.example`).

3. Get a free Groq API key (fast Llama/OSS inference) for extraction + generation:
   https://console.groq.com/keys

4. Run the pipeline for your first batch of papers:
   ```bash
   cd src
   python3 ingest.py --query "cat:cs.CL AND abs:hallucination AND abs:retrieval" --max_papers 15
   ```

5. Launch the app:
   ```bash
   streamlit run app.py
   ```

## Example queries to try

- "Which papers use graph-based retrieval for hallucination reduction?"
- "Which papers use ensemble methods to reduce hallucination?"
- "What datasets are used to evaluate retrieval-augmented generation methods?"
- "Compare methods used across papers that address entity-level hallucination"

## Known limitations / future work

- **Keyword-based graph search, not LLM-generated Cypher.** The router currently extracts
  stopword-filtered keywords and searches method/dataset/title fields for matches. A more
  powerful version would have the LLM write Cypher directly from the question, enabling
  multi-hop queries (e.g. "papers that cite methods used by paper X").
- **Extraction schema covers Paper → Author → Method → Dataset only.** The originally scoped
  Metric, Limitation, and Future Work node types are a natural extension — useful for questions
  like "what limitations do papers using method X report?"
- **Section-aware PDF parsing is unreliable** on some paper layouts (multi-column academic PDFs
  often defeat simple regex-based header detection). Currently falls back to using the first
  ~6000 characters of raw extracted text, which works well in practice but isn't guaranteed to
  capture limitations/conclusions sections buried later in longer papers.

## Tech stack
Python, arXiv API, PyMuPDF, Neo4j (AuraDB), ChromaDB, OpenAI SDK (Groq + LM Studio local
inference), Streamlit, pyvis

## Resume bullet
"Developed a GraphRAG research assistant that converts AI papers into a citation and concept
knowledge graph, combining vector retrieval with Cypher-based graph queries for paper comparison,
method discovery, and evidence-backed summarization. Built a provider-agnostic LLM layer using
the OpenAI SDK, supporting both cloud (Groq) and local (LM Studio) inference with validated
extraction quality parity between the two."
