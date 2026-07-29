"""MCP tools wrapping the RAG module: ingest, query, and cross-comparison."""
import logging
from typing import Optional

from src.rag.chunking import TextChunker
from src.rag.vector_store import VectorStore
from src.config import CHUNK_OVERLAP, CHUNK_SIZE

logger = logging.getLogger(__name__)

_vector_store: Optional[VectorStore] = None
_chunker: Optional[TextChunker] = None


def _get_vector_store() -> VectorStore:
    """Lazily create a shared VectorStore (embedding model is expensive to load)."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


def _get_chunker() -> TextChunker:
    """Lazily create a shared TextChunker."""
    global _chunker
    if _chunker is None:
        _chunker = TextChunker(chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    return _chunker


def rag_ingest(
    doc_id: str,
    text: str,
    titre_papier: str = "",
    pages_metadata: Optional[dict[int, str]] = None,
) -> dict[str, bool | dict | str | None]:
    """
    Chunk and ingest a document into the vector store, skipping already-ingested docs.

    Args:
        doc_id: Document identifier (e.g. 'arxiv_2405.xxxxx')
        text: Full document text (used when pages_metadata is not provided)
        titre_papier: Paper title for metadata
        pages_metadata: Optional {page_num: page_text} mapping for page-aware chunking

    Returns:
        {success, data: {chunks_ingested, already_ingested}, error}
    """
    if not doc_id or not doc_id.strip():
        return {"success": False, "data": None, "error": "Empty doc_id"}

    try:
        vector_store = _get_vector_store()

        existing = vector_store.get_document_chunks(doc_id)
        if existing:
            logger.debug(f"Document {doc_id} already ingested ({len(existing)} chunks), skipping")
            return {
                "success": True,
                "data": {"chunks_ingested": 0, "already_ingested": True},
                "error": None,
            }

        chunker = _get_chunker()
        chunks = chunker.chunk_document(text, doc_id, titre_papier, pages_metadata)

        if not chunks:
            return {"success": False, "data": None, "error": "No text to chunk"}

        result = vector_store.ingest_chunks(chunks)
        if not result["success"]:
            return {"success": False, "data": None, "error": result["error"]}

        return {
            "success": True,
            "data": {"chunks_ingested": result["count"], "already_ingested": False},
            "error": None,
        }

    except Exception as e:
        logger.error(f"rag_ingest failed for {doc_id}: {str(e)}", exc_info=True)
        return {"success": False, "data": None, "error": str(e)}


def rag_query(question: str, k: int = 5) -> dict[str, bool | dict | str | None]:
    """
    Query the vector store for the k most relevant passages.

    Args:
        question: Natural language question
        k: Number of passages to retrieve

    Returns:
        {success, data: {results: [{texte, papier, page, score, chunk_id}]}, error}
    """
    result = _get_vector_store().query(question, top_k=k)
    if not result["success"]:
        return {"success": False, "data": None, "error": result["error"]}

    results = [
        {
            "chunk_id": r["chunk_id"],
            "texte": r["texte"],
            "papier": r["titre_papier"],
            "doc_id": r["doc_id"],
            "page": r["page"],
            "score": r["similarity"],
        }
        for r in result["results"]
    ]

    return {"success": True, "data": {"results": results}, "error": None}


def compare_methods(
    methods: list[dict],
    criteria: list[str],
) -> dict[str, bool | dict | str | None]:
    """
    Build a comparison table by querying, for each paper, the passage that best
    matches each criterion — scoped to that specific paper via doc_id_filter.

    Without this scoping, a query like "Paper Title Performance" searches the WHOLE
    corpus: the (long, distinctive) paper title text dominates the embedding and tends
    to pull back the SAME top-1 chunk (usually that paper's own abstract) regardless of
    which criterion is appended, so every column of a row collapses onto one repeated
    excerpt — the exact "not informative" table this replaces.

    The query text is the CRITERION ALONE, not "{question} {criterion}": doc_id_filter
    already resolves *which paper*, so prepending the (much longer) original question
    would just reintroduce the same domination problem one level down — within a single
    paper's chunks, the long question would drown out the short criterion again and
    different criteria would keep collapsing onto the same top-1 chunk.

    Args:
        methods: [{"doc_id": ..., "titre": ...}, ...] — papers to compare, one row each
        criteria: Comparison criteria (e.g. ["Architecture", "Performance"])

    Returns:
        {success, data: {table: {titre: {criterion: {texte, papier, page, score}}}}, error}
    """
    if not methods or not criteria:
        return {"success": False, "data": None, "error": "methods and criteria are required"}

    vector_store = _get_vector_store()
    table: dict[str, dict[str, Optional[dict]]] = {}

    for method in methods:
        doc_id = method.get("doc_id")
        titre = method.get("titre") or doc_id or "Unknown"
        table[titre] = {}
        for criterion in criteria:
            result = vector_store.query(criterion, top_k=1, doc_id_filter=doc_id)

            if result["success"] and result["results"]:
                top = result["results"][0]
                table[titre][criterion] = {
                    "texte": top["texte"],
                    "papier": top["titre_papier"],
                    "page": top["page"],
                    "score": top["similarity"],
                }
            else:
                table[titre][criterion] = None

    return {"success": True, "data": {"table": table}, "error": None}
