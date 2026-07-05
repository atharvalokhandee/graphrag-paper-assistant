"""Extracts clean text from paper PDFs, with a rough section split.

Academic PDFs are messy (2-column layout, headers/footers, figure captions).
This does a best-effort job -- good enough for LLM extraction, not perfect.
"""
import re
import fitz  # PyMuPDF
from dataclasses import dataclass
from typing import Dict


@dataclass
class ParsedPaper:
    full_text: str
    sections: Dict[str, str]  # e.g. {"abstract": "...", "introduction": "...", "conclusion": "..."}


COMMON_SECTION_HEADERS = [
    "abstract", "introduction", "related work", "background",
    "method", "methodology", "approach", "experiments", "results",
    "evaluation", "discussion", "limitations", "conclusion",
    "future work", "references",
]


def extract_text(pdf_path: str) -> str:
    """Pull raw text from all pages, in reading order."""
    doc = fitz.open(pdf_path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text("text"))
    doc.close()
    return "\n".join(text_parts)


def split_into_sections(full_text: str) -> Dict[str, str]:
    """Naive section splitter: looks for lines that match known headers.

    This is intentionally simple. If it misses sections on a given paper,
    that's fine -- entity_extractor.py can also work off full_text directly.
    """
    lines = full_text.split("\n")
    sections: Dict[str, list] = {}
    current_section = "preamble"
    sections[current_section] = []

    header_pattern = re.compile(
        r"^\s*\d*\.?\s*(" + "|".join(COMMON_SECTION_HEADERS) + r")\s*$",
        re.IGNORECASE,
    )

    for line in lines:
        match = header_pattern.match(line.strip())
        if match:
            current_section = match.group(1).lower()
            sections.setdefault(current_section, [])
        else:
            sections[current_section].append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if "".join(v).strip()}


def parse_pdf(pdf_path: str) -> ParsedPaper:
    full_text = extract_text(pdf_path)
    sections = split_into_sections(full_text)
    return ParsedPaper(full_text=full_text, sections=sections)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        parsed = parse_pdf(sys.argv[1])
        print("Sections found:", list(parsed.sections.keys()))
        print("\n--- Abstract (if found) ---")
        print(parsed.sections.get("abstract", "(not detected, check preamble)")[:500])
