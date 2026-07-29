"""Global configuration and constants for DeepScholar."""
import os
from functools import lru_cache
from pathlib import Path
from typing import Final

from anthropic import Anthropic
from dotenv import load_dotenv

# Paths
PROJECT_ROOT: Final[Path] = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
PAPERS_DIR: Final[Path] = Path(os.getenv("PAPERS_DIR", DATA_DIR / "papers"))
CHROMA_DB_PATH: Final[Path] = Path(os.getenv("CHROMA_DB_PATH", DATA_DIR / "chroma_db"))
REPORTS_DIR: Final[Path] = Path(os.getenv("REPORTS_DIR", DATA_DIR / "reports"))
LOGS_DIR: Final[Path] = DATA_DIR / "logs"

# Ensure directories exist
for directory in [DATA_DIR, PAPERS_DIR, CHROMA_DB_PATH, REPORTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# API Keys
ANTHROPIC_API_KEY: Final[str] = os.getenv("ANTHROPIC_API_KEY", "")
TAVILY_API_KEY: Final[str] = os.getenv("TAVILY_API_KEY", "")

# RAG Configuration
EMBEDDING_MODEL: Final[str] = "all-MiniLM-L6-v2"
CHUNK_SIZE: Final[int] = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: Final[int] = int(os.getenv("CHUNK_OVERLAP", "50"))
COLLECTION_NAME: Final[str] = "deepscholar_papers"

# Agent Loop Configuration
MAX_TOURS: Final[int] = int(os.getenv("MAX_TOURS", "5"))
# Minimum research passes before synthesis is allowed (capped by MAX_TOURS): guarantees
# a visibly iterative agentic loop instead of stopping after a single tour.
MIN_TOURS: Final[int] = int(os.getenv("MIN_TOURS", "3"))
MAX_PAPERS_PAR_TOUR: Final[int] = int(os.getenv("MAX_PAPERS_PAR_TOUR", "5"))
SEUIL_COUVERTURE: Final[float] = float(os.getenv("SEUIL_COUVERTURE", "0.8"))

# Search Configuration
ARXIV_MAX_RESULTS: Final[int] = 10
TAVILY_MAX_RESULTS: Final[int] = 5

# Native tool-calling Act phase (see agent/researcher.py): bounds how many concrete tool
# invocations (search_arxiv/search_web/follow_citation) the LLM may issue per tour before
# being forced to stop, independent of it calling finish_tour itself — keeps a chatty model
# from blowing the tour's time/cost budget while still letting IT decide which tool, with
# which arguments, and in which order (never a hardcoded Python sequence).
MAX_TOOL_CALLS_PER_TOUR: Final[int] = int(os.getenv("MAX_TOOL_CALLS_PER_TOUR", "5"))

# Agentic behaviours (all toggleable so the demo can trim the budget) ----------
# Relevance filtering before download: keep candidates whose abstract is
# semantically close enough to the question (local embeddings, no API cost).
ENABLE_RELEVANCE_FILTER: Final[bool] = os.getenv("ENABLE_RELEVANCE_FILTER", "1") == "1"
RELEVANCE_THRESHOLD: Final[float] = float(os.getenv("RELEVANCE_THRESHOLD", "0.15"))
# Web search inside the loop (needs TAVILY_API_KEY).
ENABLE_WEB_SEARCH: Final[bool] = os.getenv("ENABLE_WEB_SEARCH", "1") == "1"
# Citation following (aller-retour n°3): chase frequently-cited missing papers.
ENABLE_CITATION_FOLLOWING: Final[bool] = os.getenv("ENABLE_CITATION_FOLLOWING", "1") == "1"
CITATION_MIN_COUNT: Final[int] = int(os.getenv("CITATION_MIN_COUNT", "2"))
MAX_CITATION_FOLLOWS_PAR_TOUR: Final[int] = int(os.getenv("MAX_CITATION_FOLLOWS_PAR_TOUR", "2"))

# Source credibility (Semantic Scholar enrichment: citation count + venue).
# Purely a ranking signal — NEVER a hard filter (niche/uncited papers stay eligible).
ENABLE_CREDIBILITY_SCORING: Final[bool] = os.getenv("ENABLE_CREDIBILITY_SCORING", "1") == "1"
SEMANTIC_SCHOLAR_TIMEOUT: Final[int] = int(os.getenv("SEMANTIC_SCHOLAR_TIMEOUT", "10"))
# Optional free API key (https://www.semanticscholar.org/product/api) — lifts the harsh
# anonymous rate limit (HTTP 429) so credibility enrichment works reliably.
SEMANTIC_SCHOLAR_API_KEY: Final[str] = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
# OpenAlex (https://openalex.org) — free, no key, generous rate limit — is the PRIMARY
# source for finding the most-cited/foundational papers on a topic (incl. non-ArXiv works
# like IEEE/journal landmark papers). Providing a contact e-mail joins the faster "polite
# pool"; optional but recommended.
OPENALEX_MAILTO: Final[str] = os.getenv("OPENALEX_MAILTO", "") or os.getenv("SMTP_FROM", "")
CREDIBILITY_CITATION_WEIGHT: Final[float] = float(os.getenv("CREDIBILITY_CITATION_WEIGHT", "0.3"))
CREDIBILITY_VENUE_BONUS: Final[float] = float(os.getenv("CREDIBILITY_VENUE_BONUS", "0.15"))
# Non-exhaustive allowlist of well-known venues — extend freely, this only ever boosts ranking.
# Semantic Scholar sometimes returns the acronym ("NeurIPS") and sometimes the spelled-out
# name ("Neural Information Processing Systems"), so both forms are listed for major venues.
KNOWN_VENUES: Final[frozenset[str]] = frozenset(
    v.lower()
    for v in [
        "NeurIPS", "NIPS", "Neural Information Processing Systems",
        "ICML", "International Conference on Machine Learning",
        "ICLR", "International Conference on Learning Representations",
        "AAAI", "IJCAI",
        "ACL", "Association for Computational Linguistics",
        "EMNLP", "Empirical Methods in Natural Language Processing",
        "NAACL", "COLING",
        "CVPR", "Computer Vision and Pattern Recognition",
        "ICCV", "ECCV", "European Conference on Computer Vision",
        "SIGIR", "WWW", "KDD", "WSDM",
        "Nature", "Science", "PNAS",
        "JMLR", "Journal of Machine Learning Research",
        "TACL", "TPAMI",
    ]
)

# Citation graph: below this many edges, the graph is uninformative (disconnected dots)
# and the report omits it entirely rather than publishing a meaningless scatter plot.
CITATION_GRAPH_MIN_EDGES: Final[int] = int(os.getenv("CITATION_GRAPH_MIN_EDGES", "2"))
# Fuzzy title-matching threshold for resolving references to corpus papers (difflib ratio).
CITATION_TITLE_MATCH_THRESHOLD: Final[float] = float(
    os.getenv("CITATION_TITLE_MATCH_THRESHOLD", "0.82")
)

# Coverage signal (context given to the Critic — NOT the Critic's own verdict.couverture,
# which stays a pure LLM judgment). Probing k>1 chunks per angle and averaging their
# similarity, instead of only the single best match, makes the signal sensitive to
# *breadth* of coverage: a lone great chunk no longer saturates the score forever,
# leaving room for it to keep rising as more genuinely relevant chunks are ingested.
COVERAGE_PROBE_K: Final[int] = int(os.getenv("COVERAGE_PROBE_K", "5"))

# Coverage calibration: raw MiniLM cosine similarity rarely exceeds ~0.70 even for a
# perfectly on-topic chunk, so an un-calibrated coverage score plateaus around 65–70%
# and never "feels" strong. We therefore report coverage RELATIVE to what counts as a
# strong match for this embedding model: per probe, score = min(1, mean_topk / TARGET).
# This keeps the signal monotonic (division by a constant + clamp preserves ordering)
# while letting a well-covered corpus legitimately reach 90–100%.
COVERAGE_TARGET_SIM: Final[float] = float(os.getenv("COVERAGE_TARGET_SIM", "0.80"))

# Email delivery (optional): send the report + summary to a user-provided address.
# Configure an SMTP server in .env to enable the "envoyer par e-mail" button.
SMTP_HOST: Final[str] = os.getenv("SMTP_HOST", "")
SMTP_PORT: Final[int] = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER: Final[str] = os.getenv("SMTP_USER", "")
SMTP_PASSWORD: Final[str] = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM: Final[str] = os.getenv("SMTP_FROM", "") or os.getenv("SMTP_USER", "")
SMTP_USE_TLS: Final[bool] = os.getenv("SMTP_USE_TLS", "1") == "1"

# Post-generation citation grounding check (agent/synthesizer.py output): minimum cosine
# similarity between a cited claim and the excerpt(s) actually shown for that [n] before
# it's considered "grounded". Best-effort, log-only, never blocks report generation —
# a permissive threshold is fine here since false positives just add log noise.
CITATION_GROUNDING_THRESHOLD: Final[float] = float(
    os.getenv("CITATION_GROUNDING_THRESHOLD", "0.25")
)

# Safety
REQUEST_TIMEOUT: Final[int] = 30

# Centralized LLM client: every LLM call goes through one shared factory, for call
# sites that don't need their own instance lifecycle (e.g. one-off tools). Agent
# classes with dedicated needs (retries, model overrides) may still construct their
# own Anthropic client.
CHEAP_MODEL: Final[str] = "claude-haiku-4-5-20251001"


@lru_cache(maxsize=1)
def get_anthropic_client() -> Anthropic:
    """Return a shared, lazily-created Anthropic client."""
    if not ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY not set")
    return Anthropic(api_key=ANTHROPIC_API_KEY)
