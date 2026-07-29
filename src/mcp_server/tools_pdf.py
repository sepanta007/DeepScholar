"""MCP tools wrapping the PDF pipeline: download, read, extract metadata."""
import logging
from typing import Optional

from src.pdf_pipeline.downloader import download_pdf as _download_pdf
from src.pdf_pipeline.extractor import extract_metadata as _extract_metadata
from src.pdf_pipeline.extractor import read_pdf as _read_pdf

logger = logging.getLogger(__name__)


def download_pdf(url: str, doc_id: Optional[str] = None) -> dict[str, bool | dict | str | None]:
    """
    Download a paper's PDF (ArXiv abs/pdf links are normalized automatically).

    Args:
        url: URL of the PDF or ArXiv abstract page
        doc_id: Optional identifier used to name the cached file

    Returns:
        {success, data: {path, filename, cached}, error}
    """
    result = _download_pdf(url=url, doc_id=doc_id)
    if not result["success"]:
        return {"success": False, "data": None, "error": result["error"]}

    return {
        "success": True,
        "data": {
            "path": result["path"],
            "filename": result["filename"],
            "cached": result["cached"],
        },
        "error": None,
    }


def read_pdf(path: str) -> dict[str, bool | dict | str | None]:
    """
    Extract cleaned text from a downloaded PDF, page by page.

    Args:
        path: Local path to the PDF file

    Returns:
        {success, data: {pages, tables, num_tables, full_text, num_pages}, error}
    """
    result = _read_pdf(path)
    if not result["success"]:
        return {"success": False, "data": None, "error": result["error"]}

    return {
        "success": True,
        "data": {
            "pages": result["pages"],
            "tables": result.get("tables", {}),
            "num_tables": result.get("num_tables", 0),
            "full_text": result["full_text"],
            "num_pages": result["num_pages"],
        },
        "error": None,
    }


def extract_metadata(path: str) -> dict[str, bool | dict | str | None]:
    """
    Extract title, authors, year and the isolated References section from a PDF.

    Args:
        path: Local path to the PDF file

    Returns:
        {success, data: {title, authors, year, references_text}, error}
    """
    result = _extract_metadata(path)
    if not result["success"]:
        return {"success": False, "data": None, "error": result["error"]}

    return {
        "success": True,
        "data": {
            "title": result["title"],
            "authors": result["authors"],
            "year": result["year"],
            "references_text": result["references_text"],
        },
        "error": None,
    }
