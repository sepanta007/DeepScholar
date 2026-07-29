"""Citation tracking: parse references, detect key papers, build citation graphs."""
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless rendering — no display server on CI/hackathon boxes
import matplotlib.pyplot as plt
import networkx as nx

from src.config import CITATION_GRAPH_MIN_EDGES, CITATION_TITLE_MATCH_THRESHOLD, REPORTS_DIR

logger = logging.getLogger(__name__)

# Splits a numbered References block into entries: "[12] ..." or "12. ..." at line start.
ENTRY_SPLIT_RE = re.compile(r"\n(?=\s*(?:\[\d+\]|\d{1,3}\.)\s)")
LEADING_MARKER_RE = re.compile(r"^\s*(?:\[\d+\]|\d{1,3}\.)\s*")
# Fallback for author-year bibliographies (no numeric markers): a new entry starts at a
# line beginning with a capitalised surname followed by a comma + initial/name, e.g.
# "Vaswani, A.; ..." or "Devlin, Jacob, ...".
AUTHOR_YEAR_SPLIT_RE = re.compile(r"\n(?=[A-Z][A-Za-z''\-]+,\s*[A-Z])")
# A reference title is heuristically the run of text after a year in parentheses/brackets.
TITLE_AFTER_YEAR_RE = re.compile(r"(?:\(|\b)(19|20)\d{2}[a-z]?(?:\)|\.)?\s*[.,]?\s*(.+)")
_YEAR_RE = re.compile(r"(19|20)\d{2}")
# IEEE style puts the title in straight ("...") or smart (“...”/„...“) double quotes.
_QUOTED_TITLE_RE = re.compile(r'["“”„]([^"“”„]{8,300})["“”„]')


def extract_references(references_text: str) -> dict[str, bool | dict | str | None]:
    """
    Split a raw References/Bibliography block into individual, cleaned entries.

    Args:
        references_text: Raw text of the References section (see
            pdf_pipeline.extractor.extract_metadata's `references_text`)

    Returns:
        {success, data: {references: [{raw, titre_guess}]}, error}
    """
    if not references_text or not references_text.strip():
        return {"success": True, "data": {"references": []}, "error": None}

    normalized = references_text.replace("\r\n", "\n")
    raw_entries = ENTRY_SPLIT_RE.split(normalized)
    # Numbered split didn't fire (author-year bibliography) → try the surname pattern.
    if len(raw_entries) <= 2:
        alt = AUTHOR_YEAR_SPLIT_RE.split(normalized)
        if len(alt) > len(raw_entries):
            raw_entries = alt

    references = []
    for raw_entry in raw_entries:
        entry = " ".join(line.strip() for line in raw_entry.splitlines() if line.strip())
        entry = LEADING_MARKER_RE.sub("", entry).strip()
        if len(entry) < 10:
            continue
        # Skip a stray section header that survived isolation (e.g. "References").
        if entry.lower() in {"references", "bibliography"}:
            continue

        references.append({"raw": entry, "titre_guess": _guess_reference_title(entry)})

    logger.info(f"Extracted {len(references)} reference entries")
    return {"success": True, "data": {"references": references}, "error": None}


def _guess_reference_title(entry: str) -> str:
    """
    Best-effort guess of a reference's title, across the citation styles PDFs actually use:

    1. IEEE / numbered style — the title sits in QUOTES after the authors and the year is
       at the END: `A. Vaswani et al., "Attention is all you need," NeurIPS, 2017.`
       (This is the common CS style and was previously mis-parsed as the AUTHOR list, so
       foundational papers like "Attention Is All You Need" never surfaced.)
    2. Author-year style — the title follows the year: `Vaswani, A. (2017). Attention...`
    3. Fallback — first substantial sentence after the year, else the entry head.
    """
    # (1) Quoted title (IEEE) — straight or smart double quotes. Take the longest quoted
    #     span so a short quoted term inside a title doesn't win over the real title.
    quoted = _QUOTED_TITLE_RE.findall(entry)
    if quoted:
        best = max((q.strip(" .,") for q in quoted), key=len)
        if len(best) > 8:
            return best

    match = TITLE_AFTER_YEAR_RE.search(entry)
    if match:
        candidate = match.group(2).strip(" .,")
        first_sentence = candidate.split(". ")[0].strip(" .,")
        if len(first_sentence) > 8:
            return first_sentence

    # Fallback: drop everything up to the year (usually the author block), then take
    # the first substantial sentence — that's the title far more often than entry[:120],
    # which tended to be "Surname, A.; Surname, B.; ...".
    year = _YEAR_RE.search(entry)
    tail = entry[year.end():] if year else entry
    for segment in re.split(r"(?<=\.)\s+", tail):
        segment = segment.strip(" .,")
        letters = re.sub(r"[^A-Za-z]", "", segment)
        # A real title has enough letters and isn't just initials/venue noise.
        if len(segment) > 15 and len(letters) > 12 and " " in segment:
            return segment[:160]

    return entry[:120].strip(" .,")


def _titles_similar(a: str, b: str) -> bool:
    """Whether two normalized titles are the same reference despite extraction noise."""
    if not a or not b:
        return False
    return SequenceMatcher(None, a, b).ratio() >= CITATION_TITLE_MATCH_THRESHOLD


def _cluster_references(references_by_doc: dict[str, list[str]]) -> list[dict]:
    """
    Group reference titles that are the SAME paper despite PDF-extraction noise, using
    the same fuzzy matching as citation_graph() (strict equality misses almost every
    real match). Returns one entry per cluster with the set of citing documents.

    Returns:
        [{"title": first-seen original title, "norm": representative, "docs": {doc_id}}]
    """
    clusters: list[dict] = []
    for doc_id, titles in references_by_doc.items():
        for title in titles:
            norm = _normalize_title(title)
            if len(norm) < 6:  # too short to be a reliable title (extraction junk)
                continue
            match = next((c for c in clusters if _titles_similar(norm, c["norm"])), None)
            if match is None:
                clusters.append({"title": title, "norm": norm, "docs": {doc_id}})
            else:
                match["docs"].add(doc_id)
    return clusters


def count_citations(references_by_doc: dict[str, list[str]]) -> dict[str, int]:
    """
    Count how many distinct source documents cite each fuzzy-clustered title.

    Args:
        references_by_doc: {doc_id: [reference_title, ...]}

    Returns:
        {representative_title: citation_count} (fuzzy-clustered, so title variants
        from different papers are counted as ONE cited work)
    """
    return {c["title"]: len(c["docs"]) for c in _cluster_references(references_by_doc)}


def find_missing_frequently_cited(
    references_by_doc: dict[str, list[str]],
    known_titles: list[str],
    min_count: int = 2,
) -> list[str]:
    """
    Find titles cited by >= min_count already-read papers but absent from the corpus —
    candidates for a follow-up ArXiv search ("foundational paper discovery").

    Uses fuzzy clustering (not strict equality) both to group reference variants and to
    decide whether a cited work is already in the corpus — otherwise PDF-extraction
    noise makes this return almost nothing (the aller-retour n°3 never fired).

    Args:
        references_by_doc: {doc_id: [reference_title, ...]}
        known_titles: Titles already present in the corpus
        min_count: Minimum number of distinct citing papers required

    Returns:
        Titles worth searching for, most-cited first
    """
    known_norm = [_normalize_title(t) for t in known_titles if t]
    frequent = [c for c in _cluster_references(references_by_doc) if len(c["docs"]) >= min_count]
    frequent.sort(key=lambda c: len(c["docs"]), reverse=True)

    missing = []
    for cluster in frequent:
        if any(_titles_similar(cluster["norm"], kn) for kn in known_norm):
            continue  # already in the corpus (fuzzy match) — no need to fetch it
        missing.append(cluster["title"])
    return missing


def _normalize_title(title: str) -> str:
    """Lowercase + strip punctuation for fuzzy title matching."""
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def citation_graph(
    references_by_doc: dict[str, list[str]],
    titles_by_doc: Optional[dict[str, str]] = None,
    output_path: Optional[str] = None,
) -> dict[str, bool | dict | str | None]:
    """
    Build and render a citation graph: an edge from paper A to paper B means
    A's References section cites B.

    Args:
        references_by_doc: {doc_id: [reference_title, ...]}
        titles_by_doc: Optional {doc_id: paper_title} for readable node labels
        output_path: Where to save the PNG (defaults to REPORTS_DIR/citation_graph.png)

    Returns:
        {success, data: {image_path, num_nodes, num_edges, most_cited}, error}
    """
    if not references_by_doc:
        return {"success": False, "data": None, "error": "No citation data provided"}

    titles_by_doc = titles_by_doc or {}

    try:
        graph = nx.DiGraph()
        for doc_id in references_by_doc:
            label = titles_by_doc.get(doc_id, doc_id)
            graph.add_node(doc_id, label=label)

        norm_to_doc = {_normalize_title(titles_by_doc.get(d, d)): d for d in references_by_doc}

        for doc_id, references in references_by_doc.items():
            for ref_title in references:
                target = _best_fuzzy_match(_normalize_title(ref_title), norm_to_doc)
                if target and target != doc_id:
                    graph.add_edge(doc_id, target)

        num_edges = graph.number_of_edges()
        sufficient = num_edges >= CITATION_GRAPH_MIN_EDGES

        image_path = None
        if sufficient:
            dest = Path(output_path) if output_path else REPORTS_DIR / "citation_graph.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            _render_graph(graph, titles_by_doc, dest)
            image_path = str(dest)
        else:
            logger.info(
                f"Citation graph has only {num_edges} edge(s) (< {CITATION_GRAPH_MIN_EDGES}), "
                "skipping render — would be an uninformative scatter of disconnected points."
            )

        in_degrees = dict(graph.in_degree())
        most_cited = sorted(in_degrees.items(), key=lambda kv: kv[1], reverse=True)[:5]

        return {
            "success": True,
            "data": {
                "image_path": image_path,
                "sufficient": sufficient,
                "num_nodes": graph.number_of_nodes(),
                "num_edges": num_edges,
                "most_cited": [
                    {"doc_id": doc_id, "titre": titles_by_doc.get(doc_id, doc_id), "citations": count}
                    for doc_id, count in most_cited
                    if count > 0
                ],
            },
            "error": None,
        }

    except Exception as e:
        error_msg = f"Failed to build citation graph: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "data": None, "error": error_msg}


def _best_fuzzy_match(ref_title_norm: str, norm_to_doc: dict[str, str]) -> Optional[str]:
    """
    Find the corpus document whose (normalized) title best matches a reference title.

    Exact matching was rejected here: OCR/extraction noise means references almost
    never match a corpus title byte-for-byte, which used to leave citation graphs
    with zero edges (a scatter of disconnected points). A fuzzy ratio recovers the
    real matches while still requiring a high similarity to avoid false positives.

    Args:
        ref_title_norm: Normalized (lowercase, punctuation-stripped) reference title
        norm_to_doc: {normalized_corpus_title: doc_id}

    Returns:
        The best-matching doc_id if its similarity clears CITATION_TITLE_MATCH_THRESHOLD,
        else None
    """
    if not ref_title_norm:
        return None

    best_doc_id = None
    best_ratio = 0.0
    for corpus_title_norm, doc_id in norm_to_doc.items():
        ratio = SequenceMatcher(None, ref_title_norm, corpus_title_norm).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_doc_id = doc_id

    return best_doc_id if best_ratio >= CITATION_TITLE_MATCH_THRESHOLD else None


def _render_graph(graph: nx.DiGraph, titles_by_doc: dict[str, str], dest: Path) -> None:
    """Render a networkx DiGraph to a PNG file."""
    plt.figure(figsize=(10, 8))
    layout = nx.spring_layout(graph, seed=42, k=0.8)

    in_degrees = dict(graph.in_degree())
    node_sizes = [400 + 300 * in_degrees.get(n, 0) for n in graph.nodes()]

    nx.draw_networkx_nodes(graph, layout, node_size=node_sizes, node_color="#4C78A8", alpha=0.9)
    nx.draw_networkx_edges(graph, layout, arrowstyle="-|>", arrowsize=12, alpha=0.5)

    labels = {n: (titles_by_doc.get(n, n)[:30]) for n in graph.nodes()}
    nx.draw_networkx_labels(graph, layout, labels=labels, font_size=8)

    plt.title("Citation graph")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(dest, dpi=150)
    plt.close()
