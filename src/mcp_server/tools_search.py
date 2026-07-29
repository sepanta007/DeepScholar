"""Search tools — ArXiv papers and general web search (Tavily)."""
import logging
from datetime import datetime, timedelta
from typing import Optional

import arxiv

from src.config import ARXIV_MAX_RESULTS, TAVILY_API_KEY, TAVILY_MAX_RESULTS

logger = logging.getLogger(__name__)

_arxiv_client = arxiv.Client()


def arxiv_search(
    query: str,
    max_results: int = ARXIV_MAX_RESULTS,
    date_min: Optional[str] = None,
) -> dict[str, bool | dict | str | None]:
    """
    Search ArXiv for papers matching a query.

    Args:
        query: Search query (title/abstract keywords)
        max_results: Maximum number of results to return
        date_min: Optional ISO date string (YYYY-MM-DD); only papers published
                  on or after this date are returned

    Returns:
        {success, data: {results: [{titre, auteurs, abstract, date, pdf_url, arxiv_id}]}, error}
    """
    if not query or not query.strip():
        return {"success": False, "data": None, "error": "Empty query"}

    min_date: Optional[datetime] = None
    if date_min:
        try:
            min_date = datetime.fromisoformat(date_min)
        except ValueError:
            return {"success": False, "data": None, "error": f"Invalid date_min: {date_min}"}

    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        results = []
        for result in _arxiv_client.results(search):
            published = result.published.replace(tzinfo=None) if result.published else None
            if min_date and published and published < min_date:
                continue

            results.append(
                {
                    "titre": result.title,
                    "auteurs": [a.name for a in result.authors],
                    "abstract": result.summary,
                    "date": published.isoformat() if published else None,
                    "pdf_url": result.pdf_url,
                    "arxiv_id": result.get_short_id(),
                }
            )

        logger.info(f"arxiv_search('{query}') -> {len(results)} results")
        return {"success": True, "data": {"results": results}, "error": None}

    except Exception as e:
        error_msg = f"ArXiv search failed: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "data": None, "error": error_msg}


def web_search(
    query: str,
    max_results: int = TAVILY_MAX_RESULTS,
) -> dict[str, bool | dict | str | None]:
    """
    Search the web via Tavily (blogs, benchmarks, documentation, Papers With Code, ...).

    Args:
        query: Search query
        max_results: Maximum number of results to return

    Returns:
        {success, data: {results: [{titre, url, snippet}]}, error}
    """
    if not query or not query.strip():
        return {"success": False, "data": None, "error": "Empty query"}

    if not TAVILY_API_KEY:
        return {"success": False, "data": None, "error": "TAVILY_API_KEY not set"}

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(query=query, max_results=max_results)

        results = [
            {
                "titre": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": item.get("content", ""),
            }
            for item in response.get("results", [])
        ]

        logger.info(f"web_search('{query}') -> {len(results)} results")
        return {"success": True, "data": {"results": results}, "error": None}

    except Exception as e:
        error_msg = f"Web search failed: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "data": None, "error": error_msg}


def watch_topic(
    topic: str,
    days: int = 7,
    max_results: int = ARXIV_MAX_RESULTS,
) -> dict[str, bool | dict | str | None]:
    """
    Veille scientifique: return the most recent ArXiv papers on a topic published
    within the last `days` days, sorted newest first.

    Args:
        topic: Subject to monitor (e.g. "retrieval augmented generation")
        days: Look-back window in days (default 7 = "papers of the week")
        max_results: Maximum number of recent papers to return

    Returns:
        {success, data: {since, results: [{titre, auteurs, abstract, date, pdf_url, arxiv_id}]}, error}
    """
    if not topic or not topic.strip():
        return {"success": False, "data": None, "error": "Empty topic"}
    if days <= 0:
        return {"success": False, "data": None, "error": "days must be positive"}

    since = datetime.now() - timedelta(days=days)

    try:
        # Sort by submission date so we scan the freshest papers first, then
        # keep only those inside the look-back window.
        search = arxiv.Search(
            query=topic,
            max_results=max_results * 5,  # over-fetch, then filter by date
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )

        results = []
        for result in _arxiv_client.results(search):
            published = result.published.replace(tzinfo=None) if result.published else None
            if published and published < since:
                break  # results are date-sorted: nothing older is relevant
            results.append(
                {
                    "titre": result.title,
                    "auteurs": [a.name for a in result.authors],
                    "abstract": result.summary,
                    "date": published.isoformat() if published else None,
                    "pdf_url": result.pdf_url,
                    "arxiv_id": result.get_short_id(),
                }
            )
            if len(results) >= max_results:
                break

        logger.info(f"watch_topic('{topic}', {days}d) -> {len(results)} recent papers")
        return {
            "success": True,
            "data": {"since": since.date().isoformat(), "results": results},
            "error": None,
        }

    except Exception as e:
        error_msg = f"watch_topic failed: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "data": None, "error": error_msg}
