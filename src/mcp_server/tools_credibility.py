"""Source credibility enrichment via Semantic Scholar (citation count + venue).

This is a RANKING signal only — never a hard filter. A paper that already passed the
semantic relevance filter is never dropped for lacking citations or an unrecognized venue;
niche/very recent papers routinely have zero citations without being irrelevant.

Best-effort by design: any network/API failure returns {success: False} and callers must
fall back to treating every candidate as "no credibility signal available" rather than
interrupting the research loop (same {success, data, error} contract as every other tool).
"""
import logging
import math
import re
import time

import requests

from src.config import (
    CREDIBILITY_CITATION_WEIGHT,
    CREDIBILITY_VENUE_BONUS,
    KNOWN_VENUES,
    OPENALEX_MAILTO,
    SEMANTIC_SCHOLAR_API_KEY,
    SEMANTIC_SCHOLAR_TIMEOUT,
)

logger = logging.getLogger(__name__)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"


_QUERY_STOPWORDS = frozenset(
    "compare comparer comparaison et en the a of for vs versus les des du de la le un une "
    "and or with how what which quel quelle entre sur dans du les latest recent survey".split()
)


def _reconstruct_abstract(inverted_index: dict | None) -> str:
    """Rebuild an abstract from OpenAlex's inverted-index representation."""
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        for idx in idxs:
            positions.append((idx, word))
    positions.sort()
    return " ".join(word for _, word in positions)[:600]


def _clean_query(query: str) -> str:
    """Strip years, punctuation and filler words so the topic terms drive the search."""
    q = re.sub(r"\b(19|20)\d{2}\b", " ", query or "")
    q = re.sub(r"[^\w\s-]", " ", q)
    return " ".join(w for w in q.split() if len(w) > 1 and w.lower() not in _QUERY_STOPWORDS)


def _openalex_title_search(query_text: str, per_page: int) -> list[dict]:
    """One OpenAlex title-search call, sorted by citation count (most-cited first)."""
    if not query_text.strip():
        return []
    params = {
        "filter": f"title.search:{query_text}",
        "sort": "cited_by_count:desc",
        "per_page": min(per_page, 50),
        "select": "id,title,abstract_inverted_index,cited_by_count,publication_year,primary_location,doi",
    }
    if OPENALEX_MAILTO:
        params["mailto"] = OPENALEX_MAILTO

    return _openalex_fetch(params)


def _openalex_fulltext_search(query_text: str, per_page: int) -> list[dict]:
    """
    Full-text relevance search (title + abstract + fulltext), in OpenAlex's relevance
    order. Used as a fallback for multi-method/comparison queries where no single title
    holds every term — it stays on-topic (e.g. RAG papers) instead of matching an
    ambiguous single term out of context (e.g. 'RAPTOR' → biology).
    """
    if not query_text.strip():
        return []
    params = {
        "search": query_text,
        "per_page": min(per_page, 50),
        "select": "id,title,abstract_inverted_index,cited_by_count,publication_year,primary_location,doi",
    }
    if OPENALEX_MAILTO:
        params["mailto"] = OPENALEX_MAILTO
    return _openalex_fetch(params)


def _openalex_fetch(params: dict) -> list[dict]:
    """Run one OpenAlex /works request and normalize the results to our paper dict."""
    response = requests.get(OPENALEX_WORKS_URL, params=params, timeout=SEMANTIC_SCHOLAR_TIMEOUT)
    response.raise_for_status()
    papers = []
    for work in response.json().get("results", []) or []:
        title = (work.get("title") or "").strip()
        if not title:
            continue
        source = (work.get("primary_location") or {}).get("source") or {}
        venue = (source.get("display_name") or "").strip()
        doi = work.get("doi") or ""  # full https://doi.org/... URL
        papers.append(
            {
                "titre": title,
                "abstract": _reconstruct_abstract(work.get("abstract_inverted_index")),
                "arxiv_id": "",
                "url": doi or work.get("id") or "",
                "external_citations": work.get("cited_by_count") or 0,
                "venue": venue,
                "known_venue": _is_known_venue(venue),
                "year": work.get("publication_year"),
            }
        )
    return papers


def _s2_headers() -> dict:
    """Attach the Semantic Scholar API key when configured (lifts the 429 rate limit)."""
    return {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}


def _s2_get(url: str, params: dict, retries: int = 2):
    """GET with a short backoff on HTTP 429 (anonymous rate limit)."""
    for attempt in range(retries + 1):
        response = requests.get(url, params=params, headers=_s2_headers(), timeout=SEMANTIC_SCHOLAR_TIMEOUT)
        if response.status_code == 429 and attempt < retries:
            time.sleep(1.5 * (attempt + 1))
            continue
        response.raise_for_status()
        return response
    response.raise_for_status()
    return response

SEMANTIC_SCHOLAR_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
BATCH_FIELDS = "citationCount,venue"
SEARCH_FIELDS = "title,abstract,citationCount,venue,year,externalIds,url"
MAX_BATCH_SIZE = 500

_ARXIV_VERSION_RE = re.compile(r"v\d+$")


def search_influential_papers(
    query: str, limit: int = 8, pool: int = 25
) -> dict[str, bool | dict | str | None]:
    """
    Find the MOST-CITED / foundational papers on a topic via OpenAlex, sorted directly by
    citation count. Crucially this includes landmark works NOT on ArXiv (IEEE/journal/
    conference papers) — e.g. "The Graph Neural Network Model" (Scarselli, 2009) — which
    an ArXiv-only search can never surface.

    OpenAlex is free, needs no API key, and has a generous rate limit (unlike anonymous
    Semantic Scholar, which 429s constantly), so this works reliably out of the box.

    Returns:
        {success, data: {papers: [{titre, abstract, arxiv_id, url, external_citations,
        venue, known_venue, year}]}, error}
    """
    if not query or not query.strip():
        return {"success": False, "data": None, "error": "Empty query"}

    cleaned = _clean_query(query) or query.strip()

    try:
        # Primary: title-search the whole topic, most-cited first. Great for topic queries
        # ("graph neural networks" -> "The Graph Neural Network Model" at the top).
        papers = _openalex_title_search(cleaned, pool)

        # Fallback for multi-method/comparison questions (e.g. "GraphRAG RAPTOR Self-RAG"):
        # no single title holds every method name, so fall back to a full-text relevance
        # search, which stays on-topic instead of matching an ambiguous term out of context.
        if len(papers) < 3:
            merged: dict[str, dict] = {p["titre"].lower(): p for p in papers}
            for paper in _openalex_fulltext_search(cleaned, pool):
                merged.setdefault(paper["titre"].lower(), paper)
            papers = list(merged.values())

        papers.sort(key=lambda p: p["external_citations"], reverse=True)
        logger.info(f"OpenAlex search '{cleaned}' -> {len(papers)} papers (top {limit} kept)")
        return {"success": True, "data": {"papers": papers[:limit]}, "error": None}

    except Exception as e:
        error_msg = f"OpenAlex search failed: {str(e)}"
        logger.warning(error_msg)
        return {"success": False, "data": None, "error": error_msg}


def _strip_version(arxiv_id: str) -> str:
    """Semantic Scholar's ARXIV: external-ID lookup rejects version suffixes (e.g. '...v6')."""
    return _ARXIV_VERSION_RE.sub("", arxiv_id)


def fetch_credibility(arxiv_ids: list[str]) -> dict[str, bool | dict | str | None]:
    """
    Batch-fetch citation counts and publication venues for a list of ArXiv IDs.

    Args:
        arxiv_ids: ArXiv IDs, e.g. ["2405.00123", "1809.00219v2"]

    Returns:
        {success, data: {arxiv_id: {citation_count, venue, known_venue}}, error}
        On failure (network, timeout, rate limit), success=False and data=None: callers
        must treat this as "no credibility signal available", never as a reason to stop.
    """
    if not arxiv_ids:
        return {"success": True, "data": {}, "error": None}

    unique_ids = list(dict.fromkeys(arxiv_ids))[:MAX_BATCH_SIZE]  # de-dupe, preserve order
    # Keyed by the ORIGINAL (possibly versioned) id below — only the wire payload is stripped.
    payload_ids = [f"ARXIV:{_strip_version(aid)}" for aid in unique_ids]

    try:
        response = requests.post(
            SEMANTIC_SCHOLAR_BATCH_URL,
            params={"fields": BATCH_FIELDS},
            json={"ids": payload_ids},
            headers=_s2_headers(),
            timeout=SEMANTIC_SCHOLAR_TIMEOUT,
        )
        response.raise_for_status()
        results = response.json()

        data: dict[str, dict] = {}
        for arxiv_id, entry in zip(unique_ids, results):
            if not entry:
                continue
            venue = (entry.get("venue") or "").strip()
            data[arxiv_id] = {
                "citation_count": entry.get("citationCount") or 0,
                "venue": venue,
                "known_venue": _is_known_venue(venue),
            }

        logger.info(f"Semantic Scholar credibility fetched for {len(data)}/{len(unique_ids)} papers")
        return {"success": True, "data": data, "error": None}

    except Exception as e:
        error_msg = f"Semantic Scholar enrichment failed: {str(e)}"
        logger.warning(error_msg)
        return {"success": False, "data": None, "error": error_msg}


def _is_known_venue(venue: str) -> bool:
    """Best-effort substring check against the KNOWN_VENUES allowlist."""
    if not venue:
        return False
    venue_lower = venue.lower()
    return any(known in venue_lower for known in KNOWN_VENUES)


def credibility_boost(
    citation_count: int,
    known_venue: bool,
    citation_weight: float = CREDIBILITY_CITATION_WEIGHT,
    venue_bonus: float = CREDIBILITY_VENUE_BONUS,
) -> float:
    """
    Combine citation count (log-scaled) and venue reputation into a single ranking boost.

    Args:
        citation_count: Raw citation count (0 if unknown/unavailable)
        known_venue: Whether the venue matched KNOWN_VENUES
        citation_weight: Weight applied to the log-scaled citation signal
        venue_bonus: Flat bonus added when the venue is recognized

    Returns:
        A small non-negative boost, meant to be ADDED to a similarity score — never to
        replace it, so a highly-relevant-but-uncited niche paper still ranks well.
    """
    citation_signal = min(1.0, math.log1p(max(0, citation_count)) / math.log1p(1000))
    boost = citation_weight * citation_signal
    if known_venue:
        boost += venue_bonus
    return boost
