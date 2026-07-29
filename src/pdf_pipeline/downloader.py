"""PDF downloading with ArXiv URL normalization and redirect handling."""
import logging
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import requests

from src.config import PAPERS_DIR, REQUEST_TIMEOUT

logger = logging.getLogger(__name__)

ARXIV_ABS_PATTERN = re.compile(r"arxiv\.org/abs/([\w.\-/]+?)(v\d+)?/?$")
ARXIV_PDF_PATTERN = re.compile(r"arxiv\.org/pdf/([\w.\-/]+?)(v\d+)?(\.pdf)?/?$")


def normalize_arxiv_url(url: str) -> str:
    """
    Convert an ArXiv 'abs' page URL into its direct PDF URL.

    Args:
        url: Any URL (ArXiv abs/pdf page or arbitrary PDF link)

    Returns:
        A URL that points directly at a downloadable PDF
    """
    abs_match = ARXIV_ABS_PATTERN.search(url)
    if abs_match:
        arxiv_id = abs_match.group(1)
        version = abs_match.group(2) or ""
        return f"https://arxiv.org/pdf/{arxiv_id}{version}.pdf"

    pdf_match = ARXIV_PDF_PATTERN.search(url)
    if pdf_match and not url.endswith(".pdf"):
        arxiv_id = pdf_match.group(1)
        version = pdf_match.group(2) or ""
        return f"https://arxiv.org/pdf/{arxiv_id}{version}.pdf"

    return url


def _slugify(value: str) -> str:
    """Turn an arbitrary string into a filesystem-safe slug."""
    slug = re.sub(r"[^\w.\-]+", "_", value.strip())
    return slug.strip("_") or "document"


def _filename_for(url: str, doc_id: Optional[str]) -> str:
    """Derive a stable .pdf filename from doc_id or the URL itself."""
    if doc_id:
        return f"{_slugify(doc_id)}.pdf"

    path = urlparse(url).path
    candidate = Path(path).stem or "document"
    return f"{_slugify(candidate)}.pdf"


def download_pdf(
    url: str,
    doc_id: Optional[str] = None,
    dest_dir: Path = PAPERS_DIR,
    overwrite: bool = False,
) -> dict[str, bool | str | None]:
    """
    Download a PDF, following ArXiv redirects and reusing cached files.

    Args:
        url: URL of the PDF (ArXiv abs/pdf link or direct PDF URL)
        doc_id: Optional identifier used to name the file (e.g. 'arxiv_2405.001')
        dest_dir: Destination directory for downloaded PDFs
        overwrite: Re-download even if the file already exists locally

    Returns:
        Status dict with {success, path, filename, cached, error}
    """
    if not url or not url.strip():
        return {"success": False, "path": None, "filename": None, "cached": False, "error": "Empty URL"}

    resolved_url = normalize_arxiv_url(url.strip())
    filename = _filename_for(resolved_url, doc_id)
    dest_path = Path(dest_dir) / filename

    if dest_path.exists() and not overwrite:
        logger.info(f"PDF already cached at {dest_path}, skipping download")
        return {"success": True, "path": str(dest_path), "filename": filename, "cached": True, "error": None}

    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(
            resolved_url,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": "DeepScholar/1.0 (research agent)"},
            allow_redirects=True,
            stream=True,
        )
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower() and not resolved_url.endswith(".pdf"):
            logger.warning(f"Unexpected content-type '{content_type}' for {resolved_url}")

        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.info(f"Downloaded PDF to {dest_path} ({dest_path.stat().st_size} bytes)")
        return {"success": True, "path": str(dest_path), "filename": filename, "cached": False, "error": None}

    except requests.RequestException as e:
        error_msg = f"Download failed for {resolved_url}: {str(e)}"
        logger.error(error_msg)
        dest_path.unlink(missing_ok=True)
        return {"success": False, "path": None, "filename": None, "cached": False, "error": error_msg}
    except OSError as e:
        error_msg = f"Failed to write PDF to disk: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "path": None, "filename": None, "cached": False, "error": error_msg}
