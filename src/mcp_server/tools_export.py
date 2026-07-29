"""MCP tools for the final deliverables: reading-list recommendation and report export."""
import logging

from src.agent.prompts import PromptManager, extract_json
from src.config import CHEAP_MODEL, get_anthropic_client
from src.report.pdf_exporter import export_pdf

logger = logging.getLogger(__name__)


def recommend_papers(
    question: str,
    candidate_papers: list[dict],
    corpus_summary: str = "",
) -> dict[str, bool | dict | str | None]:
    """
    Produce a prioritized, justified reading list from candidate papers.

    Args:
        question: Original research question
        candidate_papers: List of {titre, abstract, citations?} dicts (e.g. from
            arxiv_search results or citation_graph's most_cited)
        corpus_summary: Short summary of what's already covered in the corpus

    Returns:
        {success, data: {reading_list: [{titre, pourquoi, ordre, niveau}]}, error}
    """
    if not question or not question.strip():
        return {"success": False, "data": None, "error": "Empty question"}
    if not candidate_papers:
        return {"success": False, "data": None, "error": "No candidate papers provided"}

    try:
        candidates_text = "\n".join(_format_candidate(p) for p in candidate_papers)

        system_prompt, user_prompt = PromptManager.get_recommender_prompt(
            question=question,
            corpus_summary=corpus_summary or "No prior summary available.",
            candidate_papers=candidates_text,
        )

        client = get_anthropic_client()
        message = client.messages.create(
            model=CHEAP_MODEL,
            max_tokens=800,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            timeout=30.0,
        )
        response_text = message.content[0].text

        payload = extract_json(response_text)
        if payload is None:
            return {"success": False, "data": None, "error": "Invalid JSON in response"}

        reading_list = payload.get("reading_list", [])
        logger.info(f"recommend_papers -> {len(reading_list)} papers")
        return {"success": True, "data": {"reading_list": reading_list}, "error": None}

    except Exception as e:
        error_msg = f"recommend_papers failed: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "data": None, "error": error_msg}


def _format_candidate(paper: dict) -> str:
    """
    Format one candidate paper for the recommender prompt, surfacing credibility
    signals (intra-corpus citations, external citations, venue) alongside the
    abstract — never to exclude a candidate, only so the LLM can justify its picks
    with real evidence (including explicitly choosing a niche, uncited paper).
    """
    signals = []
    if paper.get("citations"):
        signals.append(f"{paper['citations']} citation(s) intra-corpus")
    if paper.get("external_citations"):
        signals.append(f"{paper['external_citations']} citation(s) (Semantic Scholar)")
    if paper.get("venue"):
        signals.append(f"venue: {paper['venue']}")
    if paper.get("connexe"):
        signals.append("papier adjacent non demandé explicitement")

    signal_str = f" [{', '.join(signals)}]" if signals else ""
    arxiv_id = paper.get("arxiv_id", "")
    id_str = f" (arXiv:{arxiv_id})" if arxiv_id else ""
    return f"- {paper.get('titre', 'Unknown')}{id_str}{signal_str}: {paper.get('abstract', '')[:300]}"


def export_report(
    markdown_text: str,
    filename: str = "rapport",
    citation_urls: dict[int, str] | None = None,
) -> dict[str, bool | dict | str | None]:
    """
    Persist a Markdown report and export it as a PDF.

    Args:
        markdown_text: Full Markdown report content
        filename: Base filename (without extension) for the saved files
        citation_urls: Optional {n: url} making [n] citations clickable in the PDF

    Returns:
        {success, data: {markdown_path, pdf_path}, error}
    """
    if not markdown_text or not markdown_text.strip():
        return {"success": False, "data": None, "error": "Empty report"}

    result = export_pdf(markdown_text, filename, citation_urls=citation_urls)
    if not result["success"]:
        return {"success": False, "data": None, "error": result["error"]}

    return {
        "success": True,
        "data": {"markdown_path": result["markdown_path"], "pdf_path": result["pdf_path"]},
        "error": None,
    }
