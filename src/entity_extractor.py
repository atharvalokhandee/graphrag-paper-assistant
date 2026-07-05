"""Extracts structured entities from a paper's text using an LLM.

Start with the 4-node version (Paper, Author, Method, Dataset) to get the
pipeline working end to end. Once that's solid, switch to EXTRACTION_SCHEMA_FULL
to add Metric, Limitation, and Future Work.
"""
import json
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings

client = Groq(api_key=settings.groq_api_key)


# ---- Phase 1: minimal schema (build and test this first) ----
EXTRACTION_PROMPT_MINIMAL = """You are an information extraction system for AI/ML research papers.
Given the abstract and introduction of a paper, extract the following as strict JSON.
Do not include any text outside the JSON object.

Schema:
{{
  "title": "string",
  "authors": ["string", ...],
  "methods": ["string", ...],       // named methods/techniques/models proposed or used, e.g. "DistilBERT fine-tuning", "graph-based retrieval"
  "datasets": ["string", ...]       // named datasets used for evaluation, e.g. "IMDB 25K", "HotpotQA"
}}

Rules:
- Only extract methods/datasets that are explicitly named in the text.
- If a field has no clear values, return an empty list.
- Do not invent authors -- use exactly the names given.

Paper text:
---
{paper_text}
---

JSON:"""


# ---- Phase 2: full schema (add once phase 1 works reliably) ----
EXTRACTION_PROMPT_FULL = """You are an information extraction system for AI/ML research papers.
Given sections of a paper (abstract, methodology, results, conclusion/limitations/future work),
extract the following as strict JSON. Do not include any text outside the JSON object.

Schema:
{{
  "title": "string",
  "authors": ["string", ...],
  "methods": ["string", ...],
  "datasets": ["string", ...],
  "metrics": [
    {{"name": "string", "value": "string", "method": "string"}}
      // e.g. {{"name": "F1", "value": "0.89", "method": "graph-based retrieval"}}
  ],
  "limitations": ["string", ...],
  "future_work": ["string", ...]
}}

Rules:
- Only extract what is explicitly stated. Do not infer or guess numeric results.
- Keep each limitation/future_work item to one concise sentence.
- If a section is missing from the text, return an empty list for related fields.

Paper text:
---
{paper_text}
---

JSON:"""


def _clean_json_response(raw: str) -> dict:
    """Strip markdown code fences etc. before parsing."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json\n", "", 1) if cleaned.startswith("json\n") else cleaned
    return json.loads(cleaned)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def extract_entities(paper_text: str, full_schema: bool = False, max_chars: int = 12000) -> dict:
    """Call the LLM to extract structured entities from paper text.

    max_chars truncates very long papers to stay within context/rate limits --
    abstract + intro + conclusion is usually enough signal for extraction.
    """
    prompt_template = EXTRACTION_PROMPT_FULL if full_schema else EXTRACTION_PROMPT_MINIMAL
    prompt = prompt_template.format(paper_text=paper_text[:max_chars])

    response = client.chat.completions.create(
        model=settings.extraction_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,  # deterministic extraction
    )

    raw_output = response.choices[0].message.content
    return _clean_json_response(raw_output)


if __name__ == "__main__":
    # Manual sanity check with a tiny fake abstract
    sample_text = """
    Title: Reducing Hallucination in RAG via Graph-Based Retrieval
    Authors: A. Sharma, B. Iyer
    Abstract: We propose a graph-based retrieval method to reduce hallucination
    in retrieval-augmented generation systems. We evaluate on HotpotQA and
    NaturalQuestions, achieving a 12% reduction in hallucination rate compared
    to dense vector retrieval baselines.
    """
    result = extract_entities(sample_text, full_schema=False)
    print(json.dumps(result, indent=2))
