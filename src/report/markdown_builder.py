"""Assembles the final DeepScholar Markdown report from session data.

The report is always in French (paper titles/authors excepted). Deterministic sections
(process table, bibliography) are assembled purely from session data — no LLM call, no
invented numbers. The narrative sections — explicit answer to the question or
state-of-the-art review, the comparison table, tensions/limits, future directions — come
from the Synthesizer LLM call (agent/synthesizer.py) when available. If it failed, a report
is still produced: the executive summary and tensions/limits fall back to a mechanical
summary built from the Critic's raw verdict, while the comparison table and future
directions simply don't appear (there is no mechanical replacement for either).
"""
import re
from datetime import datetime
from typing import Optional

_VALID_ARXIV_ID_RE = re.compile(r"^[\w.\-/]{5,40}$")

_MOIS_FR = [
    "janvier", "février", "mars", "avril", "mai", "juin", "juillet",
    "août", "septembre", "octobre", "novembre", "décembre",
]

# Human-readable labels for the reading-list "niveau" enum from recommend_papers.
_NIVEAU_LABELS = {
    "fondateur": "Fondateur",
    "etat_de_l_art": "État de l'art",
    "etat_de_lart": "État de l'art",
    "application": "Application",
}


def _french_date(when: Optional[datetime] = None) -> str:
    """Return a French long-form date, e.g. '9 juillet 2026' (no locale dependency)."""
    when = when or datetime.now()
    return f"{when.day} {_MOIS_FR[when.month - 1]} {when.year}"


def niveau_label(niveau: Optional[str]) -> str:
    """Prettify a reading-list level enum ('etat_de_l_art' -> 'État de l'art')."""
    if not niveau:
        return ""
    return _NIVEAU_LABELS.get(niveau.strip().lower(), niveau.replace("_", " ").capitalize())


def citation_urls(bibliography: Optional[list[dict]]) -> dict[int, str]:
    """
    Map each bibliography number [n] to the paper's web page, so [n] citations can be
    made clickable in the report and the UI. Prefers the ArXiv abstract page.
    """
    urls: dict[int, str] = {}
    for i, paper in enumerate(bibliography or [], start=1):
        arxiv_id = (paper.get("arxiv_id") or "").strip()
        url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else (paper.get("pdf_url") or "")
        if url:
            urls[i] = url
    return urls


def build_markdown_report(
    question: str,
    plan: Optional[dict] = None,
    tours: Optional[list[dict]] = None,
    final_verdict: Optional[dict] = None,
    synthesis: Optional[dict] = None,
    bibliography: Optional[list[dict]] = None,
    reading_list: Optional[list[dict]] = None,
    citation_graph_path: Optional[str] = None,
    citation_graph_note: Optional[str] = None,
    report_date: Optional[str] = None,
) -> str:
    """
    Build the full Markdown research report.

    Args:
        question: Original research question
        plan: ResearchPlan.to_dict() (main_angles, search_strategy, sub_questions)
        tours: List of TourState.to_dict() from the orchestrator session
        final_verdict: CriticVerdict.to_dict() from the last tour (coverage, trous, contradictions)
        synthesis: SynthesisResult.to_dict() from agent/synthesizer.py — the LLM-written
            narrative (mode, titre_section_principale, corps_principal, tableau_comparatif,
            tensions_et_limites, directions_futures). None if the synthesis call failed
            (mechanical fallback used for the executive summary and tensions/limits only).
        bibliography: [{titre, auteurs, date, arxiv_id, pdf_url}] for every paper read
        reading_list: recommend_papers()'s [{titre, pourquoi, ordre, niveau}]
        citation_graph_path: Path to a rendered citation graph PNG, if it was informative enough
        citation_graph_note: Explanation to show instead when the graph was too sparse to render

    Returns:
        Complete Markdown document as a string
    """
    tours = tours or []
    bibliography = bibliography or []
    citation_index = _build_citation_index(bibliography)

    sections = [
        f"# Rapport de recherche : {question}",
        f"*{report_date or _french_date()}*",
        "",
    ]

    if synthesis and synthesis.get("corps_principal"):
        sections.append(_build_synthesis_main_section(synthesis))
    else:
        sections.append(_build_executive_summary(question, final_verdict))

    sections.append(_build_context_section(plan))
    sections.append(_build_process_section(tours))

    if synthesis and (synthesis.get("tableau_comparatif") or "").strip():
        sections.append(_build_comparison_section(synthesis))

    sections.append(_build_tensions_section(synthesis, final_verdict))

    if synthesis and synthesis.get("directions_futures"):
        sections.append(_build_future_directions_section(synthesis))

    # Only include the citation-graph section when there is an actual graph image —
    # an empty/sparse graph adds nothing, so the section is dropped entirely.
    if citation_graph_path:
        sections.append(_build_citation_graph_section(citation_graph_path))

    if reading_list:
        sections.append(_build_reading_list_section(reading_list))

    sections.append(_build_bibliography_section(bibliography, citation_index))

    return "\n\n".join(s for s in sections if s.strip())


def _build_synthesis_main_section(synthesis: dict) -> str:
    """Render the LLM-written narrative: explicit answer, or state-of-the-art review."""
    title = synthesis.get("titre_section_principale") or "Synthèse"
    body = synthesis.get("corps_principal", "")
    return f"## {title}\n\n{body}"


def _build_executive_summary(question: str, final_verdict: Optional[dict]) -> str:
    """Mechanical fallback used only when the Synthesizer LLM call failed."""
    coverage = final_verdict.get("couverture") if final_verdict else None
    coverage_str = f"{coverage:.0%}" if coverage is not None else "non évaluée"
    return (
        "## Résumé exécutif\n\n"
        f"Cette recherche a exploré la question : *{question}*. "
        f"Couverture finale estimée par le module Critique : **{coverage_str}**.\n\n"
        "*(La synthèse narrative détaillée n'a pas pu être générée pour cette session — "
        "seul ce résumé mécanique est disponible.)*"
    )


def _build_context_section(plan: Optional[dict]) -> str:
    if not plan:
        return ""

    lines = ["## Contexte et stratégie de recherche", ""]
    angles = plan.get("main_angles", [])
    if angles:
        lines.append("**Axes de recherche principaux :** " + ", ".join(angles))
        lines.append("")

    strategy = plan.get("search_strategy", "")
    if strategy:
        lines.append(f"**Stratégie :** {strategy}")
        lines.append("")

    sub_questions = plan.get("sub_questions", [])
    if sub_questions:
        lines.append("**Sous-questions explorées :**")
        for sq in sub_questions:
            lines.append(f"- {sq.get('question', '')}")

    return "\n".join(lines)


def _build_process_section(tours: list[dict]) -> str:
    lines = ["## Processus de recherche (boucle agentique)", ""]

    if not tours:
        lines.append("Aucun tour de recherche enregistré.")
        return "\n".join(lines)

    lines.append(f"**{len(tours)} tour(s)** de recherche effectué(s) :")
    lines.append("")
    lines.append("| Tour | Requêtes | Papiers ingérés | Couverture |")
    lines.append("|------|----------|-----------------|------------|")

    for tour in tours:
        queries = ", ".join(tour.get("queries", [])) or "-"
        ingested = tour.get("papers_ingested", 0)
        coverage = tour.get("coverage_after", 0.0)
        lines.append(f"| {tour.get('tour_number')} | {queries} | {ingested} | {coverage:.0%} |")

    return "\n".join(lines)


def _build_comparison_section(synthesis: dict) -> str:
    """
    Render the LLM-written comparison table (Synthesizer's `tableau_comparatif`).

    Unlike the other synthesis sections, this one is inserted verbatim as returned by
    the LLM — a full Markdown pipe table, one row per paper — rather than wrapped with
    extra formatting here. The Synthesizer writes each cell as a short, sourced ([n])
    sentence from the same excerpts it already used for the narrative, instead of a raw
    truncated RAG chunk: mechanically picking a top-1 chunk per (paper, criterion) too
    often landed on a reference list or figure caption, not readable content.
    """
    return f"## Tableau comparatif\n\n{synthesis['tableau_comparatif'].strip()}"


def _build_tensions_section(synthesis: Optional[dict], final_verdict: Optional[dict]) -> str:
    """
    Contradictions, incoherences, and disparities between the question and what the
    corpus actually covers. Prefers the Synthesizer's own analysis (which explicitly
    reasons about disparities vs. the question); falls back to the Critic's raw
    trous/contradictions lists if the synthesis call failed.
    """
    if synthesis and synthesis.get("tensions_et_limites"):
        return f"## Tensions et limites\n\n{synthesis['tensions_et_limites']}"

    if not final_verdict:
        return ""

    lines = ["## Tensions et limites", ""]
    contradictions = final_verdict.get("contradictions", [])
    trous = final_verdict.get("trous", [])

    if contradictions:
        lines.append("**Contradictions relevées :**")
        for c in contradictions:
            lines.append(f"- {c}")
        lines.append("")

    if trous:
        lines.append("**Lacunes identifiées :**")
        for gap in trous:
            lines.append(f"- {gap}")
    elif not contradictions:
        lines.append("Aucune tension ou lacune majeure identifiée par le module Critique.")

    return "\n".join(lines)


def _build_future_directions_section(synthesis: dict) -> str:
    return f"## Directions de recherche futures\n\n{synthesis['directions_futures']}"


def _build_citation_graph_section(citation_graph_path: str) -> str:
    return f"## Graphe de citations\n\n![Graphe de citations]({citation_graph_path})"


def _arxiv_url(arxiv_id: Optional[str]) -> Optional[str]:
    """Build a canonical arXiv abstract-page URL, or None for missing/malformed IDs."""
    if not arxiv_id or not _VALID_ARXIV_ID_RE.match(arxiv_id):
        return None
    return f"https://arxiv.org/abs/{arxiv_id}"


def _build_reading_list_section(reading_list: list[dict]) -> str:
    lines = ["## Pour aller plus loin", ""]
    ordered = sorted(reading_list, key=lambda r: r.get("ordre", 0))

    entries = []
    for position, item in enumerate(ordered, start=1):
        niveau = niveau_label(item.get("niveau", ""))
        niveau_str = f" *({niveau})*" if niveau else ""
        # Prefer the generic URL (works for non-arXiv papers), fall back to arXiv.
        url = item.get("url") or _arxiv_url(item.get("arxiv_id"))
        link_str = f" · [Lien]({url})" if url else ""
        # Surface real-world influence when known (citation count + recognized venue).
        cites = item.get("external_citations")
        venue = (item.get("venue") or "").strip()
        cred_bits = []
        if isinstance(cites, int) and cites > 0:
            cred_bits.append(f"{cites} citations")
        if venue:
            cred_bits.append(venue)
        cred_str = f" — *{' · '.join(cred_bits)}*" if cred_bits else ""
        # Renumber sequentially (the LLM sometimes omits/duplicates 'ordre').
        entry = (
            f"{position}. **{item.get('titre', '')}**{niveau_str}{link_str}{cred_str}  \n"
            f"   {item.get('pourquoi', '')}"
        )
        entries.append(entry)

    lines.append("\n\n".join(entries))
    return "\n".join(lines)


def _build_bibliography_section(bibliography: list[dict], citation_index: dict[str, int]) -> str:
    lines = ["## Bibliographie", ""]

    if not bibliography:
        lines.append("Aucune source enregistrée.")
        return "\n".join(lines)

    entries = []
    for paper in bibliography:
        titre = paper.get("titre", "Unknown")
        idx = citation_index.get(titre, "?")
        auteurs = ", ".join(paper.get("auteurs", [])) or "Auteurs inconnus"
        date = (paper.get("date") or "")[:10]  # drop the time component, keep YYYY-MM-DD
        arxiv_id = paper.get("arxiv_id", "")
        id_str = f" · arXiv:{arxiv_id}" if arxiv_id else ""
        url = _arxiv_url(arxiv_id) or paper.get("pdf_url")
        link_str = f" · [Lien]({url})" if url else ""
        entries.append(f"**[{idx}]** {titre} — {auteurs} ({date}){id_str}{link_str}")

    lines.append("\n\n".join(entries))
    return "\n".join(lines)


def _build_citation_index(bibliography: list[dict]) -> dict[str, int]:
    """Map each paper title to its [n] bibliography number, in reading order."""
    return {paper.get("titre", ""): i + 1 for i, paper in enumerate(bibliography)}
