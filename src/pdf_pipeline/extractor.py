"""PDF text and metadata extraction using PyMuPDF."""
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

REFERENCES_HEADER_RE = re.compile(
    r"^\s*(references|bibliography)\s*$", re.IGNORECASE | re.MULTILINE
)
STOP_SECTION_RE = re.compile(
    r"^\s*(appendix|acknowledg(e)?ments)\s*$", re.IGNORECASE | re.MULTILINE
)


def read_pdf(path: str) -> dict[str, bool | dict | str | int | None]:
    """
    Extract text from a PDF, page by page, stripping repeated headers/footers.

    Args:
        path: Path to the PDF file

    Returns:
        Status dict with {success, pages, full_text, num_pages, error}
        `pages` maps page number (0-indexed) -> cleaned page text
    """
    pdf_path = Path(path)
    if not pdf_path.exists():
        return {
            "success": False,
            "pages": {},
            "full_text": "",
            "num_pages": 0,
            "error": f"File not found: {path}",
        }

    try:
        doc = fitz.open(pdf_path)
        raw_pages = [doc[i].get_text("text") for i in range(len(doc))]
        tables_by_page = _extract_tables(doc)
        doc.close()

        cleaned_pages = _strip_repeated_headers_footers(raw_pages)

        # Append each page's tables (as Markdown) to its text so the numeric
        # benchmark results they contain get chunked and embedded into the RAG.
        pages: dict[int, str] = {}
        for i, text in enumerate(cleaned_pages):
            table_md = tables_by_page.get(i, [])
            if table_md:
                text = text + "\n\n" + "\n\n".join(table_md)
            pages[i] = text

        full_text = "\n\n".join(pages[i] for i in sorted(pages))
        num_tables = sum(len(v) for v in tables_by_page.values())

        logger.info(f"Extracted {len(pages)} pages ({num_tables} tables) from {pdf_path.name}")
        return {
            "success": True,
            "pages": pages,
            "tables": tables_by_page,
            "num_tables": num_tables,
            "full_text": full_text,
            "num_pages": len(pages),
            "error": None,
        }

    except Exception as e:
        error_msg = f"Failed to read PDF {path}: {str(e)}"
        logger.error(error_msg)
        return {
            "success": False,
            "pages": {},
            "tables": {},
            "num_tables": 0,
            "full_text": "",
            "num_pages": 0,
            "error": error_msg,
        }


def _extract_tables(doc: "fitz.Document") -> dict[int, list[str]]:
    """
    Detect tables on each page and render them as Markdown.

    PyMuPDF's table detection is best-effort; failures on a page are logged and
    skipped rather than aborting the whole read.

    Args:
        doc: An open PyMuPDF document

    Returns:
        {page_index: [markdown_table, ...]} for pages that contain tables
    """
    tables_by_page: dict[int, list[str]] = {}
    for i in range(len(doc)):
        try:
            finder = doc[i].find_tables()
        except Exception as e:  # pragma: no cover - depends on PDF internals
            logger.debug(f"Table detection failed on page {i}: {e}")
            continue

        page_tables = []
        for table in getattr(finder, "tables", []):
            try:
                md = table.to_markdown()
            except Exception:
                continue
            if md and md.strip():
                page_tables.append(md.strip())

        if page_tables:
            tables_by_page[i] = page_tables

    return tables_by_page


def _strip_repeated_headers_footers(pages: list[str]) -> list[str]:
    """
    Remove lines that repeat identically across most pages (running headers/footers).

    Args:
        pages: Raw page texts

    Returns:
        Page texts with repeated boilerplate lines removed
    """
    if len(pages) < 3:
        return [p.strip() for p in pages]

    line_counts: Counter[str] = Counter()
    for page in pages:
        lines = {line.strip() for line in page.splitlines() if line.strip()}
        line_counts.update(lines)

    threshold = max(3, int(len(pages) * 0.6))
    boilerplate = {line for line, count in line_counts.items() if count >= threshold and len(line) < 120}

    cleaned = []
    for page in pages:
        kept_lines = [line for line in page.splitlines() if line.strip() not in boilerplate]
        cleaned.append("\n".join(kept_lines).strip())

    return cleaned


def extract_metadata(path: str) -> dict[str, bool | str | list | None]:
    """
    Extract title, authors, year and the isolated References section.

    Args:
        path: Path to the PDF file

    Returns:
        Status dict with {success, title, authors, year, references_text, error}
    """
    pdf_path = Path(path)
    if not pdf_path.exists():
        return {
            "success": False,
            "title": None,
            "authors": [],
            "year": None,
            "references_text": "",
            "error": f"File not found: {path}",
        }

    try:
        doc = fitz.open(pdf_path)
        pdf_metadata = doc.metadata or {}

        title = pdf_metadata.get("title") or _guess_title(doc)
        authors = _guess_authors(pdf_metadata.get("author"))
        year = _guess_year(pdf_metadata, doc)

        full_text = "\n".join(doc[i].get_text("text") for i in range(len(doc)))
        doc.close()

        references_text = _isolate_references_section(full_text)

        return {
            "success": True,
            "title": title,
            "authors": authors,
            "year": year,
            "references_text": references_text,
            "error": None,
        }

    except Exception as e:
        error_msg = f"Failed to extract metadata from {path}: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "title": None, "authors": [], "year": None, "references_text": "", "error": error_msg}


def _guess_title(doc: "fitz.Document") -> Optional[str]:
    """Guess the paper title from the largest font span on the first page."""
    if len(doc) == 0:
        return None

    page_dict = doc[0].get_text("dict")
    best_span = None
    best_size = 0.0

    for block in page_dict.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if not text:
                    continue
                if span.get("size", 0) > best_size:
                    best_size = span["size"]
                    best_span = text

    return best_span


def _guess_authors(author_field: Optional[str]) -> list[str]:
    """Split a raw author metadata string into a list of names."""
    if not author_field:
        return []
    parts = re.split(r",|;| and ", author_field)
    return [p.strip() for p in parts if p.strip()]


def _guess_year(pdf_metadata: dict, doc: "fitz.Document") -> Optional[int]:
    """Guess publication year from PDF metadata dates, falling back to first-page text."""
    for key in ("creationDate", "modDate"):
        raw = pdf_metadata.get(key, "")
        match = re.search(r"D:(\d{4})", raw or "")
        if match:
            return int(match.group(1))

    if len(doc) > 0:
        first_page_text = doc[0].get_text("text")
        match = re.search(r"\b(19|20)\d{2}\b", first_page_text)
        if match:
            return int(match.group())

    return None


def _isolate_references_section(full_text: str) -> str:
    """Extract the text of the References/Bibliography section, if present."""
    header_match = REFERENCES_HEADER_RE.search(full_text)
    if not header_match:
        return ""

    start = header_match.end()
    stop_match = STOP_SECTION_RE.search(full_text, pos=start)
    end = stop_match.start() if stop_match else len(full_text)

    return full_text[start:end].strip()
