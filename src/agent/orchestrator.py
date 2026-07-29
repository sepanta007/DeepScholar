"""Agent orchestrator — main iterative loop for research: Plan -> Act -> Observe -> Critique -> Synthesis."""
import argparse
import json
import logging
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

from src.agent import runlock
from src.agent.critic import Critic, CriticVerdict
from src.agent.planner import Planner, ResearchPlan
from src.agent.researcher import Researcher
from src.agent.synthesizer import SynthesisResult, Synthesizer, detect_citation_contradictions
from src.config import (
    CITATION_GROUNDING_THRESHOLD,
    CITATION_MIN_COUNT,
    COVERAGE_PROBE_K,
    COVERAGE_TARGET_SIM,
    ENABLE_CITATION_FOLLOWING,
    ENABLE_CREDIBILITY_SCORING,
    ENABLE_RELEVANCE_FILTER,
    ENABLE_WEB_SEARCH,
    LOGS_DIR,
    MAX_CITATION_FOLLOWS_PAR_TOUR,
    MAX_PAPERS_PAR_TOUR,
    MAX_TOOL_CALLS_PER_TOUR,
    MAX_TOURS,
    MIN_TOURS,
    RELEVANCE_THRESHOLD,
    SEUIL_COUVERTURE,
    TAVILY_API_KEY,
)
from src.mcp_server import (
    tools_citations,
    tools_credibility,
    tools_export,
    tools_pdf,
    tools_rag,
    tools_search,
)
from src.rag.embeddings import EmbeddingManager
from src.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)


def _calibrate_coverage(mean_topk: float) -> float:
    """
    Map a raw mean-of-top-k cosine similarity to a calibrated [0,1] coverage score,
    relative to what counts as a strong match for the embedding model. Monotonic
    (division by a constant + clamp), so calibrated coverage stays non-decreasing as
    the corpus grows — it just uses the full 0–100% range instead of plateauing ~70%.
    """
    if COVERAGE_TARGET_SIM <= 0:
        return max(0.0, min(1.0, mean_topk))
    return max(0.0, min(1.0, mean_topk / COVERAGE_TARGET_SIM))


def _report_filename(question: str) -> str:
    """
    Build a clean, subject-based report filename from the research question
    (e.g. "Compare GraphRAG, RAPTOR et Self-RAG en 2025" ->
    "rapport-compare-graphrag-raptor-et-self-rag-en-2025"), instead of an opaque
    timestamp. ASCII-only and filesystem-safe.
    """
    ascii_q = unicodedata.normalize("NFKD", question or "").encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_q).strip("-").lower()[:70].strip("-")
    return f"rapport-{slug}" if slug else "rapport-deepscholar"


@dataclass
class TourState:
    """State of a single research tour."""

    tour_number: int
    queries: list[str]
    papers_found: int
    papers_ingested: int
    coverage_before: float
    coverage_after: float
    chunks_ingested: int = 0
    citation_follows: int = 0
    tool_actions: list[dict] = field(default_factory=list)
    critic_verdict: Optional[dict] = None
    continue_decision: bool = True
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class ResearchSession:
    """Complete research session with multiple tours."""

    question: str
    plan: Optional[ResearchPlan] = None
    tours: list[TourState] = field(default_factory=list)
    bibliography: list[dict] = field(default_factory=list)
    references_by_doc: dict[str, list[str]] = field(default_factory=dict)
    reading_list: Optional[list[dict]] = None
    citation_graph_path: Optional[str] = None
    final_verdict: Optional[dict] = None
    final_report: Optional[str] = None
    report_pdf_path: Optional[str] = None
    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    end_time: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "question": self.question,
            "plan": self.plan.to_dict() if self.plan else None,
            "tours": [t.to_dict() for t in self.tours],
            "bibliography": self.bibliography,
            "reading_list": self.reading_list,
            "citation_graph_path": self.citation_graph_path,
            "final_verdict": self.final_verdict,
            "final_report": self.final_report[:200] + "..."
            if self.final_report
            else None,
            "report_pdf_path": self.report_pdf_path,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_tours": len(self.tours),
        }


class Orchestrator:
    """Orchestrates the iterative research loop: search, read, memorize, self-critique, repeat."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        max_tours: int = MAX_TOURS,
        max_papers_par_tour: int = MAX_PAPERS_PAR_TOUR,
        coverage_threshold: float = SEUIL_COUVERTURE,
    ) -> None:
        """
        Initialize the orchestrator.

        Args:
            vector_store: VectorStore instance (created if None)
            max_tours: Maximum number of research tours
            max_papers_par_tour: Maximum papers to ingest per tour
            coverage_threshold: Minimum coverage for synthesis
        """
        self.vector_store = vector_store or VectorStore()
        self.planner = Planner()
        self.critic = Critic()
        self.researcher = Researcher()
        self.max_tours = max_tours
        self.max_papers_par_tour = max_papers_par_tour
        self.coverage_threshold = coverage_threshold
        self.session: Optional[ResearchSession] = None
        self.ingested_doc_ids: set[str] = set()

        logger.info(
            f"Initialized Orchestrator: max_tours={max_tours}, "
            f"coverage_threshold={coverage_threshold}"
        )

    def run(self, question: str) -> dict[str, bool | ResearchSession | str | None]:
        """
        Run the complete research loop: Plan -> (Act -> Observe -> Critique)* -> Synthèse.

        Args:
            question: Research question

        Returns:
            Status dict with {success, session, error}
        """
        if not question or not question.strip():
            return {"success": False, "session": None, "error": "Empty question"}

        try:
            runlock.acquire()
        except runlock.AgentBusyError as e:
            logger.error(str(e))
            return {"success": False, "session": None, "error": str(e)}

        try:
            self.session = ResearchSession(question=question)
            self.ingested_doc_ids = set()
            logger.info(f"Starting research session: {question}")

            # Phase 1: Plan
            logger.info("Phase 1: Planning")
            plan_result = self.planner.plan(question)
            if not plan_result["success"]:
                return {"success": False, "session": None, "error": plan_result["error"]}

            self.session.plan = plan_result["plan"]
            self._log_event(
                "PLANNING_COMPLETE",
                {
                    "sub_questions": len(self.session.plan.sub_questions),
                    "main_angles": self.session.plan.main_angles,
                },
            )

            # Phase 2: Iterative Act -> Observe -> Critique loop
            logger.info("Phase 2: Iterative search")
            previous_verdict: Optional[CriticVerdict] = None

            for tour_num in range(1, self.max_tours + 1):
                logger.info(f"=== Tour {tour_num}/{self.max_tours} ===")

                # Coverage is measured against a FIXED probe set (main_angles +
                # plan sub-questions, see `_coverage_probes`) that never changes across
                # tours — so before/after and tour-over-tour numbers are all comparable,
                # and coverage is monotonically non-decreasing as the corpus grows.
                coverage_before = self._estimate_coverage()

                tour_state = TourState(
                    tour_number=tour_num,
                    queries=[],
                    papers_found=0,
                    papers_ingested=0,
                    coverage_before=coverage_before,
                    coverage_after=coverage_before,
                )

                # Act + Observe: the LLM itself decides, via native tool-calling, which
                # concrete actions to run this tour (see agent/researcher.py) — never a
                # fixed Python sequence of queries.
                context = self._build_tour_context(tour_num, previous_verdict)
                self._run_tour_actions(tour_state, context)
                # Re-measure against the same FIXED probe set: any newly-ingested
                # relevant chunk can only raise (or leave unchanged) each probe's
                # mean-of-top-k, so coverage_after >= coverage_before, always.
                tour_state.coverage_after = self._estimate_coverage()

                # Diagnostic signal, logged BEFORE the Critic call: if this stays flat
                # tour after tour despite chunks_ingested > 0, the embedding signal
                # itself isn't moving (a RAG/corpus problem). If this signal visibly
                # moves but verdict.couverture (logged in TOUR_COMPLETE below) doesn't,
                # the Critic is the one not reacting to fresh context (a prompt/LLM
                # problem) — this event exists to tell the two apart without guessing.
                self._log_event(
                    "COVERAGE_SIGNAL",
                    {
                        "tour": tour_num,
                        "chunks_ingested_this_tour": tour_state.chunks_ingested,
                        "coverage_signal_before": round(tour_state.coverage_before, 4),
                        "coverage_signal_after": round(tour_state.coverage_after, 4),
                        "coverage_signal_delta": round(
                            tour_state.coverage_after - tour_state.coverage_before, 4
                        ),
                    },
                )

                # Critique: evaluate coverage and decide CONTINUER vs SYNTHETISER
                coverage_summary = self._get_coverage_summary()
                main_angles_str = "\n".join(self.session.plan.main_angles)
                papers_summary = (
                    f"{len(self.session.bibliography)} papers ingested total "
                    f"({tour_state.papers_ingested} this tour): "
                    + ", ".join(p["titre"] for p in self.session.bibliography[-5:])
                )

                critique_result = self.critic.evaluate(
                    papers_summary=papers_summary or "No papers ingested yet",
                    coverage_summary=coverage_summary,
                    main_angles=main_angles_str,
                    coverage_threshold=self.coverage_threshold,
                )

                if not critique_result["success"]:
                    logger.warning(f"Critique failed: {critique_result['error']}")
                    tour_state.critic_verdict = {"error": critique_result["error"]}
                    self.session.tours.append(tour_state)
                    continue

                verdict: CriticVerdict = critique_result["verdict"]
                tour_state.critic_verdict = verdict.to_dict()
                should_continue = self.critic.should_continue(verdict, self.max_tours, tour_num)

                # Floor the number of research passes: even if the Critic is satisfied
                # early, a single tour isn't a convincing agentic search — do at least
                # MIN_TOURS passes (capped by the user's max_tours) so the loop actually
                # iterates, deepens the corpus, and the coverage curve has room to climb.
                effective_min = min(self.max_tours, MIN_TOURS)
                if not should_continue and tour_num < effective_min:
                    should_continue = True
                    logger.info(f"Forcing continuation: tour {tour_num} < MIN_TOURS ({effective_min})")
                tour_state.continue_decision = should_continue

                self._log_event(
                    "TOUR_COMPLETE",
                    {
                        "tour": tour_num,
                        # Deterministic, monotonic corpus-coverage signal — this is what
                        # the UI gauge shows (rises tour after tour by construction).
                        "coverage": tour_state.coverage_after,
                        # The Critic's own LLM assessment, kept for transparency.
                        "critic_coverage": verdict.couverture,
                        "decision": verdict.decision,
                        "new_queries": verdict.nouvelles_requetes[:2],
                        "trous": verdict.trous,
                        "contradictions": verdict.contradictions,
                        # Not shown in the default presentation (see CLAUDE.md: only
                        # verdict.couverture is displayed) — surfaced in the UI's debug
                        # mode only, as the Critic's own reasoning between steps.
                        "justification": verdict.justification,
                    },
                )

                self.session.tours.append(tour_state)
                previous_verdict = verdict

                if not should_continue:
                    logger.info(
                        f"Stopping at tour {tour_num}: coverage={verdict.couverture:.2f}, "
                        f"decision={verdict.decision}"
                    )
                    self.session.final_verdict = verdict.to_dict()
                    break

                # Aller-retour: the next tour's context (built by `_build_tour_context`)
                # feeds this verdict's trous/contradictions/nouvelles_requetes to the
                # Researcher, which decides itself which tools/queries to act on — no
                # Python-side query queue to maintain.

            # Phase 3: Synthesis
            logger.info("Phase 3: Synthesis")
            self._synthesize()
            self.session.end_time = datetime.now().isoformat()

            self._log_event(
                "RESEARCH_COMPLETE",
                {
                    "total_tours": len(self.session.tours),
                    "total_papers": len(self.session.bibliography),
                    "final_coverage": self.session.tours[-1].coverage_after if self.session.tours else 0,
                },
            )

            logger.info(f"Research complete: {len(self.session.tours)} tours")
            return {"success": True, "session": self.session, "error": None}

        except Exception as e:
            error_msg = f"Orchestrator failed: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "session": None, "error": error_msg}

        finally:
            runlock.release()

    def _build_tour_context(self, tour_num: int, previous_verdict: Optional[CriticVerdict]) -> str:
        """
        Build the French situation report handed to the Researcher for this tour's Act
        phase — NOT a list of queries to execute: the LLM decides itself which tools to
        spend its budget on, this only describes the situation.

        Tour 1 has no verdict yet, so it gets the plan's own angles/sub-questions as a
        starting point. From tour 2 on, it gets the previous Critic verdict (trous,
        contradictions, nouvelles_requetes) plus any frequently-cited-but-missing titles
        detected so far — real aller-retour material, not a fixed script.

        Args:
            tour_num: 1-indexed current tour number
            previous_verdict: The prior tour's CriticVerdict, or None on tour 1

        Returns:
            A French, multi-line context string for `PromptManager.get_researcher_prompt`
        """
        session = self.session
        assert session and session.plan

        lines = [f"Question de recherche : {session.question}"]

        if previous_verdict is None:
            lines.append("\nC'est le premier tour de recherche. Axes principaux du plan :")
            lines.extend(f"- {angle}" for angle in session.plan.main_angles)
            suggested = self.planner.get_all_search_queries(session.plan)
            if suggested:
                lines.append("\nRequêtes suggérées par le plan initial (à toi d'adapter/ignorer) :")
                lines.extend(f"- {q}" for q in suggested)
        else:
            lines.append(f"\nC'est le tour {tour_num}. Verdict du Critique au tour précédent :")
            lines.append(f"Couverture jugée : {previous_verdict.couverture:.0%}")
            if previous_verdict.trous:
                lines.append("Lacunes identifiées :")
                lines.extend(f"- {g}" for g in previous_verdict.trous)
            if previous_verdict.contradictions:
                lines.append("Contradictions à arbitrer :")
                lines.extend(f"- {c}" for c in previous_verdict.contradictions)
            if previous_verdict.nouvelles_requetes:
                lines.append("Pistes de requêtes suggérées par le Critique (à toi d'adapter/ignorer) :")
                lines.extend(f"- {q}" for q in previous_verdict.nouvelles_requetes)

        if ENABLE_CITATION_FOLLOWING and session.references_by_doc:
            known_titles = [p["titre"] for p in session.bibliography]
            missing = tools_citations.find_missing_frequently_cited(
                session.references_by_doc, known_titles, min_count=CITATION_MIN_COUNT
            )
            if missing:
                lines.append(
                    f"\nPapiers cités par au moins {CITATION_MIN_COUNT} sources déjà lues mais "
                    "absents du corpus (candidats pour follow_citation) :"
                )
                lines.extend(f"- {t}" for t in missing[: MAX_CITATION_FOLLOWS_PAR_TOUR * 2])

        already_searched = [q for t in session.tours for q in t.queries]
        if already_searched:
            lines.append("\nRequêtes déjà lancées dans les tours précédents (évite de répéter) :")
            lines.extend(f"- {q}" for q in already_searched[-10:])

        lines.append(
            f"\nBudget de ce tour : au plus {self.max_papers_par_tour} nouveaux papiers ArXiv, "
            f"au plus {MAX_TOOL_CALLS_PER_TOUR} actions au total. "
            f"{len(session.bibliography)} papier(s) déjà dans le corpus."
        )
        return "\n".join(lines)

    def _run_tour_actions(self, tour_state: TourState, context: str) -> None:
        """
        Act + Observe, driven by the LLM: hands `context` and a menu of real tools
        (search_arxiv, search_web, follow_citation, finish_tour) to `Researcher`, which
        decides itself which to call, with what arguments, and reacts to each real
        result before deciding the next action — never a fixed Python sequence.

        Args:
            tour_state: TourState to update in place with counts and the executed-action
                trace (`tour_state.tool_actions`, logged for the debug view)
            context: French situation report built by `_build_tour_context`
        """
        enable_web = ENABLE_WEB_SEARCH and bool(TAVILY_API_KEY)
        enable_citation_follow = ENABLE_CITATION_FOLLOWING and bool(
            self.session and self.session.references_by_doc
        )

        executors: dict[str, Callable[[dict], dict]] = {
            "search_arxiv": self._make_search_arxiv_executor(tour_state),
        }
        if enable_web:
            executors["search_web"] = self._make_search_web_executor(tour_state)
        if enable_citation_follow:
            executors["follow_citation"] = self._make_follow_citation_executor(tour_state)

        result = self.researcher.run_tour(
            context=context,
            executors=executors,
            enable_web=enable_web,
            enable_citation_follow=enable_citation_follow,
        )

        if not result["success"]:
            logger.warning(
                f"Researcher tool loop failed (tour proceeds with corpus as-is): {result['error']}"
            )

        tour_state.tool_actions = result["actions"]
        for action in result["actions"]:
            # Logged in the order they actually happen — reason, then act, then observe —
            # so the debug UI's live feed reads as a real Plan->Act->Observe trace, not a
            # shuffled one.
            if action.get("reasoning"):
                self._log_event("RESEARCHER_THOUGHT", {"tool": action["tool"], "text": action["reasoning"]})
            self._log_event("TOOL_CALL", {"tool": action["tool"], "input": action["input"]})
            if action["output"] is not None:
                self._log_event("TOOL_RESULT", {"tool": action["tool"], "output": action["output"]})

    def _make_search_arxiv_executor(self, tour_state: TourState) -> Callable[[dict], dict]:
        """Build the `search_arxiv` tool executor: LLM-chosen query -> filter -> ingest."""

        def _execute(tool_input: dict) -> dict:
            query = (tool_input.get("query") or "").strip()
            if not query:
                return {"error": "query manquante"}

            self._log_event("SEARCH_QUERY", {"query": query})
            tour_state.queries.append(query)

            remaining_before = self.max_papers_par_tour - tour_state.papers_ingested
            if remaining_before <= 0:
                return {
                    "papers_ingeres": 0,
                    "message": f"Budget de {self.max_papers_par_tour} papiers déjà atteint ce tour.",
                }

            # Never let a single call drain more than half of what's left this tour: a
            # broad first query that matches many papers used to swallow the WHOLE tour
            # budget in one shot, starving every other sub-question/angle of a single
            # paper. Capping forces at least one more search_arxiv call (on a different
            # query/angle) to spend the rest — the LLM still freely chooses which query,
            # this only stops one greedy call from exhausting the tour by itself.
            call_cap = max(1, math.ceil(remaining_before / 2))

            search_result = tools_search.arxiv_search(query, max_results=self.max_papers_par_tour * 2)
            if not search_result["success"]:
                return {"error": search_result["error"]}

            # Filter/score relevance BEFORE downloading, so we don't read useless PDFs.
            papers = self._filter_relevant(query, search_result["data"]["results"])
            ingested_titles: list[str] = []

            for paper in papers:
                if len(ingested_titles) >= call_cap:
                    break

                doc_id = f"arxiv_{paper['arxiv_id']}"
                tour_state.papers_found += 1
                if doc_id in self.ingested_doc_ids:
                    continue  # never re-read an already-ingested paper

                try:
                    if self._ingest_paper(doc_id, paper, tour_state):
                        tour_state.papers_ingested += 1
                        ingested_titles.append(paper["titre"])
                except Exception as e:
                    logger.error(f"Ingestion failed for {doc_id}: {e}", exc_info=True)

            self._log_sources_selected(query, 0, ingested_titles)
            remaining_after = max(0, self.max_papers_par_tour - tour_state.papers_ingested)
            result = {
                "papers_trouves": len(papers),
                "papers_ingeres": len(ingested_titles),
                "titres_ingeres": ingested_titles,
                "budget_papiers_restant_ce_tour": remaining_after,
            }
            if len(ingested_titles) >= call_cap and remaining_after > 0:
                result["message"] = (
                    f"Plafond de {call_cap} papier(s) atteint pour CETTE requête (pour ne pas "
                    f"épuiser tout le budget sur une seule sous-question) — il reste "
                    f"{remaining_after} papier(s) de budget pour ce tour : lance une autre "
                    "recherche sur un angle ou une sous-question différente pour les utiliser."
                )
            return result

        return _execute

    def _make_search_web_executor(self, tour_state: TourState) -> Callable[[dict], dict]:
        """Build the `search_web` tool executor: LLM-chosen query -> Tavily -> ingest snippets."""

        def _execute(tool_input: dict) -> dict:
            query = (tool_input.get("query") or "").strip()
            if not query:
                return {"error": "query manquante"}

            self._log_event("SEARCH_QUERY", {"query": query})
            tour_state.queries.append(query)

            ingested_count = self._run_web_search(query, tour_state)
            if ingested_count:
                self._log_sources_selected(query, ingested_count, [])
            return {"resultats_ingeres": ingested_count}

        return _execute

    def _make_follow_citation_executor(self, tour_state: TourState) -> Callable[[dict], dict]:
        """Build the `follow_citation` tool executor: LLM-chosen candidate title -> ingest."""

        def _execute(tool_input: dict) -> dict:
            title = (tool_input.get("title") or "").strip()
            if not title:
                return {"error": "title manquant"}

            if tour_state.citation_follows >= MAX_CITATION_FOLLOWS_PAR_TOUR:
                return {"trouve": False, "message": "Budget de suivi de citations déjà atteint ce tour."}
            if tour_state.papers_ingested >= self.max_papers_par_tour:
                return {"trouve": False, "message": "Budget de papiers déjà atteint ce tour."}

            self._log_event("CITATION_FOLLOWED", {"cited_title": title})
            tour_state.citation_follows += 1

            search_result = tools_search.arxiv_search(title, max_results=1)
            if not search_result["success"] or not search_result["data"]["results"]:
                return {"trouve": False}

            paper = search_result["data"]["results"][0]
            doc_id = f"arxiv_{paper['arxiv_id']}"
            if doc_id in self.ingested_doc_ids:
                return {"trouve": True, "deja_dans_le_corpus": True}

            if self._ingest_paper(doc_id, paper, tour_state):
                tour_state.papers_ingested += 1
                self._log_event("FOUNDATIONAL_PAPER_ADDED", {"titre": paper["titre"], "because_cited": title})
                return {"trouve": True, "titre_ingere": paper["titre"]}
            return {"trouve": False}

        return _execute

    def _log_sources_selected(self, query: str, web_count: int, paper_titles: list[str]) -> None:
        """
        Log ONE aggregated event per search query summarizing what was ingested, instead
        of one event per web result / per paper — keeps the Streamlit feed readable.

        Args:
            query: The search query these sources were gathered for
            web_count: Number of web snippets ingested for this query
            paper_titles: Titles of ArXiv papers newly ingested for this query
        """
        if web_count == 0 and not paper_titles:
            return

        parts = []
        if paper_titles:
            parts.append(f"{len(paper_titles)} papier(s) ArXiv")
        if web_count:
            parts.append(f"{web_count} source(s) web")
        rationale = (
            f"Retenues pour leur pertinence sémantique avec la requête « {query} »."
        )

        self._log_event(
            "SOURCES_SELECTED",
            {
                "query": query,
                "summary": " et ".join(parts) + " retenus.",
                "paper_titles": paper_titles[:5],
                "rationale": rationale,
            },
        )

    def _filter_relevant(self, query: str, papers: list[dict]) -> list[dict]:
        """
        Score candidate papers by abstract-vs-query similarity (local embeddings,
        no API cost), keep only those above RELEVANCE_THRESHOLD, then re-rank the
        survivors with a credibility boost (citations/venue) — never used to exclude,
        only to prioritize among already-relevant candidates.

        Args:
            query: The search query driving this batch
            papers: arxiv_search result dicts (with 'abstract')

        Returns:
            Relevance-sorted, threshold-filtered papers (order preserved if disabled)
        """
        if not ENABLE_RELEVANCE_FILTER or not papers:
            return papers

        try:
            manager: EmbeddingManager = self.vector_store.embedding_manager
            question = f"{self.session.question} {query}" if self.session else query
            query_emb = manager.embed_text(question)
            abstracts = [(p.get("abstract") or p.get("titre") or "").strip() or "n/a" for p in papers]
            matrix = manager.embed_texts(abstracts)
            scores = EmbeddingManager.cosine_similarity_batch(query_emb, matrix)

            scored = sorted(zip(papers, scores), key=lambda ps: ps[1], reverse=True)
            kept = [(p, s) for p, s in scored if s >= RELEVANCE_THRESHOLD]
            dropped = len(scored) - len(kept)
            # Never return empty on a non-empty input: fall back to the top hit.
            if not kept:
                kept = [scored[0]]

            if dropped:
                self._log_event(
                    "RELEVANCE_FILTER",
                    {"kept": len(kept), "dropped": dropped, "threshold": RELEVANCE_THRESHOLD},
                )

            if ENABLE_CREDIBILITY_SCORING:
                kept = self._apply_credibility_boost(kept)

            return [p for p, _ in kept]

        except Exception as e:
            logger.warning(f"Relevance filtering failed, using unfiltered results: {e}")
            return papers

    def _apply_credibility_boost(
        self, scored_papers: list[tuple[dict, float]]
    ) -> list[tuple[dict, float]]:
        """
        Re-rank already-relevant candidates using a citations/venue boost (Semantic
        Scholar, best-effort). A paper that failed to fetch credibility data simply
        keeps its pure similarity score — this NEVER removes a candidate.

        Args:
            scored_papers: (paper, similarity_score) pairs that already passed the
                relevance threshold

        Returns:
            The same pairs, re-scored (similarity + boost) and re-sorted, best first
        """
        arxiv_ids = [p["arxiv_id"] for p, _ in scored_papers]
        credibility_result = tools_credibility.fetch_credibility(arxiv_ids)
        credibility_data = credibility_result["data"] if credibility_result["success"] else {}

        boosted = []
        for paper, sim_score in scored_papers:
            info = credibility_data.get(paper["arxiv_id"], {})
            boost = tools_credibility.credibility_boost(
                citation_count=info.get("citation_count", 0),
                known_venue=info.get("known_venue", False),
            )
            boosted.append((paper, sim_score + boost))

        boosted.sort(key=lambda ps: ps[1], reverse=True)
        return boosted

    def _run_web_search(self, query: str, tour_state: TourState) -> int:
        """
        Run a web search and ingest each result's snippet into the RAG memory,
        so web knowledge (benchmarks, blogs) participates in coverage/synthesis.

        Args:
            query: search query
            tour_state: current tour, whose chunks_ingested counter is updated in place
                (see COVERAGE_SIGNAL logging in `run()`)

        Returns:
            Number of web snippets newly ingested
        """
        web_result = tools_search.web_search(query)
        if not web_result["success"]:
            logger.debug(f"web_search skipped for '{query}': {web_result['error']}")
            return 0

        ingested_count = 0
        for item in web_result["data"]["results"]:
            snippet = (item.get("snippet") or "").strip()
            if len(snippet) < 40:
                continue
            url = item.get("url", "")
            doc_id = "web_" + re.sub(r"[^\w]+", "_", url)[:60]
            if doc_id in self.ingested_doc_ids:
                continue
            ingest = tools_rag.rag_ingest(doc_id=doc_id, text=snippet, titre_papier=item.get("titre", url))
            if ingest["success"]:
                self.ingested_doc_ids.add(doc_id)
                ingested_count += 1
                tour_state.chunks_ingested += ingest["data"]["chunks_ingested"]
                logger.debug(f"Web result ingested: {item.get('titre', '')} ({url})")

        return ingested_count

    def _ingest_paper(self, doc_id: str, paper: dict, tour_state: TourState) -> bool:
        """
        Download, read, extract metadata and ingest a single ArXiv paper into the RAG memory.

        Args:
            doc_id: Stable document identifier (e.g. 'arxiv_2405.001')
            paper: Result dict from tools_search.arxiv_search
            tour_state: current tour, whose chunks_ingested counter is updated in place
                (see COVERAGE_SIGNAL logging in `run()`)

        Returns:
            True if the paper was newly ingested
        """
        try:
            download_result = tools_pdf.download_pdf(paper["pdf_url"], doc_id=doc_id)
            if not download_result["success"]:
                logger.warning(f"download_pdf failed for {doc_id}: {download_result['error']}")
                return False

            read_result = tools_pdf.read_pdf(download_result["data"]["path"])
            if not read_result["success"]:
                logger.warning(f"read_pdf failed for {doc_id}: {read_result['error']}")
                return False

            ingest_result = tools_rag.rag_ingest(
                doc_id=doc_id,
                text=read_result["data"]["full_text"],
                titre_papier=paper["titre"],
                pages_metadata=read_result["data"]["pages"],
            )
            if not ingest_result["success"]:
                logger.warning(f"rag_ingest failed for {doc_id}: {ingest_result['error']}")
                return False

            self.ingested_doc_ids.add(doc_id)
            tour_state.chunks_ingested += ingest_result["data"]["chunks_ingested"]

            if not ingest_result["data"]["already_ingested"]:
                self.session.bibliography.append(
                    {
                        "doc_id": doc_id,
                        "titre": paper["titre"],
                        "auteurs": paper["auteurs"],
                        "date": paper["date"],
                        "arxiv_id": paper["arxiv_id"],
                        "pdf_url": paper["pdf_url"],
                        "abstract": paper["abstract"],
                    }
                )

                metadata_result = tools_pdf.extract_metadata(download_result["data"]["path"])
                if metadata_result["success"] and metadata_result["data"]["references_text"]:
                    refs_result = tools_citations.extract_references(metadata_result["data"]["references_text"])
                    if refs_result["success"]:
                        self.session.references_by_doc[doc_id] = [
                            r["titre_guess"] for r in refs_result["data"]["references"]
                        ]

            return True

        except Exception as e:
            logger.error(f"Ingestion exception for {doc_id}: {str(e)}", exc_info=True)
            return False

    def _coverage_probes(self) -> list[str]:
        """
        Build the FIXED list of probe strings used to measure coverage: the plan's
        main_angles PLUS its sub-question texts, decided once at Plan time and never
        changed across tours.

        Why fixed (this is the whole point of monotonic coverage): the mean of the
        top-`COVERAGE_PROBE_K` similarities for a FIXED query is monotonically
        non-decreasing as documents are added to the store — a new chunk only enters
        a probe's top-k if it scores higher than the current worst member, which can
        only raise the mean (or leave it unchanged), never lower it. So with a fixed
        probe set, coverage can only go up (or plateau) tour after tour.

        A previous version appended each tour's own search queries as extra probes to
        keep the signal "fresh". That broke comparability: every tour was scored
        against a DIFFERENT ruler (later tours probe harder, more specific gap-filling
        queries that score structurally lower), so coverage could appear to *drop*
        between tours even though the corpus only ever grew. Using main_angles + the
        plan's sub-questions gives a broad-enough fixed set (≈6 probes) to avoid the
        early saturation that plagued a 3-angle-only probe, while staying comparable.

        Returns:
            main_angles + sub-question texts, deduplicated, main_angles first
        """
        if not self.session or not self.session.plan:
            return []

        probes = list(self.session.plan.main_angles)
        for sq in self.session.plan.sub_questions:
            question = getattr(sq, "question", "").strip()
            if question and question not in probes:
                probes.append(question)
        return probes

    def _estimate_coverage(self) -> float:
        """
        Estimate research coverage by probing the RAG memory for each FIXED coverage
        probe (`_coverage_probes`) and averaging the similarity of the top-
        `COVERAGE_PROBE_K` chunks (not just the single best match).

        A pure top-1 score saturates fast: once ONE great chunk exists for a probe,
        ingesting many more genuinely relevant chunks alongside it barely moves the
        score. Averaging over k candidates makes the signal sensitive to breadth: it
        keeps rising as more relevant chunks accumulate. Combined with a FIXED probe
        set (see `_coverage_probes`), this makes coverage monotonically non-decreasing
        across tours — it can only go up or plateau, never drop.

        Returns:
            Coverage percentage (0.0 - 1.0)
        """
        if not self.session or not self.session.plan or not self.session.plan.main_angles:
            return 0.0

        scores = []
        for probe in self._coverage_probes():
            result = tools_rag.rag_query(f"{self.session.question} {probe}", k=COVERAGE_PROBE_K)
            if result["success"] and result["data"]["results"]:
                hits = [max(0.0, r["score"]) for r in result["data"]["results"]]
                scores.append(_calibrate_coverage(sum(hits) / len(hits)))
            else:
                scores.append(0.0)

        return sum(scores) / len(scores) if scores else 0.0

    def _get_coverage_summary(self) -> str:
        """
        Get a per-probe coverage summary grounded in real RAG retrieval scores AND the
        actual excerpt text of the closest match — a bare percentage previously let the
        Critic "judge" coverage from paper titles alone, with zero visibility into what
        the corpus actually says (root cause of contradictions between the Critic's
        verdict and evidence already surfaced elsewhere, e.g. the comparison table).

        Reports the same breadth-sensitive mean-of-k score as `_estimate_coverage`
        over the same FIXED probe set, plus how many of the k probed chunks actually
        cleared a reasonable bar, so the Critic can distinguish "one decent hit" from
        "solid, broad support" even when the mean score looks similar.

        Returns:
            Multi-line summary, one line per probe: "Probe: 82% (moyenne sur N extraits,
            meilleur score X%) — extrait le plus proche : « ... »"
        """
        if not self.session or not self.session.plan:
            return "No coverage data"

        parts = []
        for probe in self._coverage_probes():
            result = tools_rag.rag_query(f"{self.session.question} {probe}", k=COVERAGE_PROBE_K)
            if result["success"] and result["data"]["results"]:
                hits = result["data"]["results"]
                scores = [max(0.0, r["score"]) for r in hits]
                mean_score = _calibrate_coverage(sum(scores) / len(scores))
                excerpt = hits[0]["texte"].replace("\n", " ").strip()[:200]
                parts.append(
                    f"{probe}: {mean_score:.0%} (moyenne sur {len(hits)} extraits, "
                    f"meilleur score {scores[0]:.0%}) — extrait le plus proche : « {excerpt} »"
                )
            else:
                parts.append(f"{probe}: 0% — aucun extrait trouvé")

        return "\n".join(parts)

    def _synthesize(self) -> None:
        """
        Phase 3: gather per-paper comparison excerpts, build the citation graph and
        reading list, run the Synthesizer (narrative + LLM-written comparison table),
        assemble the final Markdown report, and export it to PDF.
        """
        session = self.session
        if not session:
            return

        comparison_table = None
        if session.bibliography and session.plan and session.plan.main_angles:
            # Full (untruncated) titles here: `_gather_synthesis_excerpts` maps them back
            # to the bibliography index by exact string match. compare_methods() itself
            # only ever uses `doc_id` to scope its queries, so the title is purely a label.
            # This is grounding material for the Synthesizer (see below), never rendered
            # mechanically — it writes `tableau_comparatif` itself from these excerpts.
            #
            # ALL papers, not just the first 5: a paper left out here gets no targeted
            # (paper, criterion) excerpt at all, only whatever the generic per-angle
            # queries happen to surface (often nothing) — the Synthesizer would then be
            # citing that paper's number from its title alone, with no real text to
            # ground the claim. Each query here is a cheap local embedding lookup
            # (no API cost), so there's no real reason to cap this artificially.
            methods = [{"doc_id": p["doc_id"], "titre": p["titre"]} for p in session.bibliography]
            comparison_result = tools_rag.compare_methods(methods, session.plan.main_angles)
            if comparison_result["success"]:
                comparison_table = comparison_result["data"]["table"]

        # Citation counts per paper — used to rank the reading list by influence.
        citations_by_doc: dict[str, int] = {}
        citation_graph_note: Optional[str] = None
        if session.references_by_doc:
            titles_by_doc = {p["doc_id"]: p["titre"] for p in session.bibliography}
            graph_result = tools_citations.citation_graph(session.references_by_doc, titles_by_doc)
            if graph_result["success"]:
                citations_by_doc = {
                    item["doc_id"]: item["citations"]
                    for item in graph_result["data"].get("most_cited", [])
                }
                if graph_result["data"]["sufficient"]:
                    session.citation_graph_path = graph_result["data"]["image_path"]
                    self._log_event("CITATION_GRAPH_BUILT", graph_result["data"])
                else:
                    # Too few edges to be informative (isolated dots) — omit the image,
                    # explain why in the report instead of publishing a meaningless plot.
                    citation_graph_note = (
                        "Peu de relations de citation directes ont été détectées entre les "
                        "papiers de ce corpus : le graphe n'est pas affiché car il ne "
                        "montrerait que des points isolés, sans intérêt analytique."
                    )

        if session.bibliography:
            # Enrich candidates with corpus-internal citation counts and present
            # the most influential first, so the recommender ranks by influence.
            candidates = sorted(
                (
                    {**p, "citations": citations_by_doc.get(p["doc_id"], 0)}
                    for p in session.bibliography
                ),
                key=lambda p: p["citations"],
                reverse=True,
            )
            # Add adjacent papers the user did NOT ask for (broadened ArXiv
            # searches on the discovered angles) — the LLM recommender filters them.
            candidates += self._gather_adjacent_candidates()
            # Add the MOST-CITED papers on the topic from Semantic Scholar — including
            # landmark works not on ArXiv (top conferences/journals) — so the reading
            # list surfaces the genuinely influential references, not just arXiv hits.
            candidates += self._gather_influential_candidates()

            if ENABLE_CREDIBILITY_SCORING:
                candidates = self._enrich_candidates_with_credibility(candidates)

            # Rank by real-world influence (external citation count) so the recommender
            # sees the most-cited, best-venue papers first.
            candidates.sort(key=lambda p: p.get("external_citations", 0), reverse=True)

            recommend_result = tools_export.recommend_papers(
                question=session.question,
                candidate_papers=candidates,
                corpus_summary=self._get_coverage_summary(),
            )
            if recommend_result["success"]:
                session.reading_list = self._attach_reading_list_urls(
                    recommend_result["data"]["reading_list"], candidates
                )

        synthesis = None
        if session.bibliography:
            synthesis, excerpts_by_index = self._run_synthesizer(comparison_table)
            self._check_narrative_consistency(comparison_table, synthesis)
            self._check_citation_grounding(synthesis, excerpts_by_index)
            self._check_comparison_table_duplication(synthesis)

        from src.report.markdown_builder import build_markdown_report, citation_urls

        session.final_report = build_markdown_report(
            question=session.question,
            plan=session.plan.to_dict() if session.plan else None,
            tours=[t.to_dict() for t in session.tours],
            final_verdict=session.final_verdict,
            synthesis=synthesis.to_dict() if synthesis else None,
            bibliography=session.bibliography,
            reading_list=session.reading_list,
            citation_graph_path=session.citation_graph_path,
            citation_graph_note=citation_graph_note,
        )

        export_result = tools_export.export_report(
            session.final_report,
            filename=_report_filename(session.question),
            citation_urls=citation_urls(session.bibliography),
        )
        if export_result["success"]:
            session.report_pdf_path = export_result["data"]["pdf_path"]
            self._log_event("REPORT_EXPORTED", export_result["data"])

    def _run_synthesizer(
        self, comparison_table: Optional[dict]
    ) -> tuple[Optional[SynthesisResult], dict[int, list[str]]]:
        """
        Invoke the Synthesizer LLM call to write the report's narrative body (explicit
        answer or state-of-the-art review, tensions/limits, future directions).

        Args:
            comparison_table: The comparison table already built for this report — its
                cells come from a DIFFERENT RAG query formulation ("Method Criterion")
                than the angle-based excerpts below, so it can surface evidence the
                Synthesizer would otherwise never see. Must be merged in, not left as
                a second, disconnected view of the same corpus (see CLAUDE.md).

        Returns:
            (synthesis, excerpts_by_index) — synthesis is None if the call failed (report
            falls back to the mechanical auto-summary in that case — never blocks the
            report entirely). excerpts_by_index is returned regardless of success so
            `_check_citation_grounding` can still report "no excerpt was even available"
            for any [n] the fallback mechanical sections might reference.
        """
        session = self.session
        if not session:
            return None, {}

        bibliography_index = "\n".join(
            f"[{i + 1}] {p['titre']} — {', '.join((p.get('auteurs') or [])[:3]) or 'auteurs inconnus'} "
            f"({(p.get('date') or '')[:4]})"
            for i, p in enumerate(session.bibliography)
        )
        excerpts, excerpts_by_index = self._gather_synthesis_excerpts(comparison_table)
        gaps = session.final_verdict.get("trous", []) if session.final_verdict else []
        contradictions = session.final_verdict.get("contradictions", []) if session.final_verdict else []

        synthesizer = Synthesizer()
        result = synthesizer.synthesize(
            question=session.question,
            bibliography_index=bibliography_index,
            excerpts=excerpts,
            gaps=gaps,
            contradictions=contradictions,
        )
        if not result["success"]:
            logger.warning(f"Synthesizer failed, falling back to mechanical summary: {result['error']}")
            return None, excerpts_by_index

        synthesis = result["synthesis"]

        # Best-effort, non-blocking internal-coherence check: flag any [n] used to
        # affirm a fact in the body AND to deny it in "tensions_et_limites".
        try:
            contradiction_flags = detect_citation_contradictions(synthesis)
            if contradiction_flags:
                logger.warning(
                    f"{len(contradiction_flags)} internal citation contradiction(s) detected in synthesis"
                )
                self._log_event(
                    "SYNTHESIS_COHERENCE_FLAG",
                    {"count": len(contradiction_flags), "flags": contradiction_flags},
                )
        except Exception as e:  # a coherence check must never break the report
            logger.debug(f"coherence check skipped: {e}")

        return synthesis, excerpts_by_index

    def _gather_synthesis_excerpts(
        self, comparison_table: Optional[dict] = None, max_per_angle: int = 3
    ) -> tuple[str, dict[int, list[str]]]:
        """
        Retrieve grounding passages for the Synthesizer, tagged with the exact
        bibliography index (`[n]`) used everywhere else in the report so the LLM's
        in-text citations line up with the final numbering. Web-sourced snippets are
        excluded here (they have no page number and aren't in the numbered
        bibliography) — they already shaped coverage/critique earlier in the loop.

        Also merges in whatever `compare_methods` already surfaced: it queries each
        paper's chunks individually (via doc_id_filter) with the bare criterion as the
        query, so it routinely finds passages the angle-based queries below (scoped to
        the whole corpus, with the full question prepended) miss entirely. These
        per-(paper, criterion) excerpts are the Synthesizer's main source for writing
        `tableau_comparatif` — without this merge it would have no way to write a
        comparison table at all, and could flatly contradict evidence already gathered
        for this exact report.

        Args:
            comparison_table: compare_methods()'s {titre: {criterion: {texte, papier, page}}} —
                used here purely as grounding material, never rendered mechanically
            max_per_angle: RAG passages retrieved per main angle

        Returns:
            (text, excerpts_by_index) — `text` is the Markdown-ish blocks grouped by
            angle, each line pre-tagged "[n] (page X) ..."; `excerpts_by_index` is the
            same excerpts as {n: [excerpt_text, ...]}, for `_check_citation_grounding`
            to verify what was ACTUALLY shown to the LLM for each citation number.
        """
        if not self.session:
            return "", {}

        doc_id_to_index = {p["doc_id"]: i + 1 for i, p in enumerate(self.session.bibliography)}
        titre_to_index = {p["titre"]: i + 1 for i, p in enumerate(self.session.bibliography)}
        angles = (self.session.plan.main_angles if self.session.plan else []) or [self.session.question]

        seen_chunks: set[tuple] = set()
        excerpts_by_index: dict[int, list[str]] = {}
        blocks = []

        def _remember(idx: int, excerpt: str) -> None:
            excerpts_by_index.setdefault(idx, []).append(excerpt)

        for angle in angles:
            result = tools_rag.rag_query(f"{self.session.question} {angle}", k=max_per_angle)
            if not result["success"] or not result["data"]["results"]:
                continue

            lines = [f"### Axe : {angle}"]
            for r in result["data"]["results"]:
                idx = doc_id_to_index.get(r["doc_id"])
                if idx is None:
                    continue  # web snippet or otherwise unindexed source — not directly citable
                key = (idx, r.get("page", 0), r["texte"][:80])
                if key in seen_chunks:
                    continue
                seen_chunks.add(key)
                excerpt = r["texte"].replace("\n", " ").strip()[:400]
                lines.append(f"[{idx}] (page {r.get('page', 0)}) {excerpt}")
                _remember(idx, excerpt)

            if len(lines) > 1:
                blocks.append("\n".join(lines))

        table_lines = []
        for cell in self._iter_comparison_cells(comparison_table):
            idx = titre_to_index.get(cell.get("papier"))
            if idx is None:
                continue
            texte = cell.get("texte") or ""
            key = (idx, cell.get("page", 0), texte[:80])
            if key in seen_chunks:
                continue
            seen_chunks.add(key)
            excerpt = texte.replace("\n", " ").strip()[:400]
            table_lines.append(f"[{idx}] (page {cell.get('page', 0)}) {excerpt}")
            _remember(idx, excerpt)

        if table_lines:
            blocks.append("### Extraits ciblés par méthode et critère\n" + "\n".join(table_lines))

        return "\n\n".join(blocks), excerpts_by_index

    @staticmethod
    def _iter_comparison_cells(comparison_table: Optional[dict]):
        """Yield every non-empty cell dict from a compare_methods() table."""
        if not comparison_table:
            return
        for criteria in comparison_table.values():
            for cell in criteria.values():
                if cell:
                    yield cell

    @staticmethod
    def _normalize_for_matching(text: str) -> str:
        """Lowercase and strip accents/diacritics for accent-insensitive substring matching."""
        text = text.lower()
        return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))

    @classmethod
    def _term_stems(cls, term: str, stem_len: int = 6) -> list[str]:
        """
        Break a (possibly French) key phrase into accent-stripped word stems.

        RAG excerpts are overwhelmingly in English while the question/keywords are in
        French — a literal substring check ("régression logistique" in "logistic
        regression") never matches. A short, accent-stripped stem per significant word
        ("logist", "regres") still matches the shared Latin root of common FR/EN
        scientific cognates without requiring a translation step.
        """
        normalized = cls._normalize_for_matching(term)
        return [w[:stem_len] for w in normalized.split() if len(w) > 4]

    def _key_terms_from_plan(self) -> set[str]:
        """
        Distinct sub-question keywords (>3 chars) from the research plan — the core
        technical subjects of the research. Shared by `_check_narrative_consistency`
        (a term denied despite being evidenced) and `_check_citation_grounding` (a term
        the claim is centered on, absent from the excerpt(s) actually cited for it).
        """
        session = self.session
        if not session or not session.plan:
            return set()
        return {
            kw.strip()
            for sq in session.plan.sub_questions
            for kw in sq.keywords
            if len(kw.strip()) > 3
        }

    def _check_narrative_consistency(
        self, comparison_table: Optional[dict], synthesis: Optional[SynthesisResult]
    ) -> None:
        """
        Best-effort post-generation guard (never blocks the report): flags a structured
        warning if a key term from the question's own sub-questions appears — via its
        FR/EN cognate stem — in a RAG excerpt already surfaced by the comparison table,
        while the narrative synthesis claims, in a sentence containing an absence
        marker, that the corpus doesn't cover it. Logged as a JSON-lines event (see
        CLAUDE.md's structured logging rule) for debugging; never alters the report.
        """
        try:
            session = self.session
            if not session or not session.plan or not synthesis or not comparison_table:
                return

            key_terms = self._key_terms_from_plan()
            if not key_terms:
                return

            table_text_norm = self._normalize_for_matching(
                " ".join(cell.get("texte") or "" for cell in self._iter_comparison_cells(comparison_table))
            )
            if not table_text_norm.strip():
                return

            narrative_text = " ".join(
                [synthesis.corps_principal or "", synthesis.tensions_et_limites or ""]
            )
            sentences_norm = [
                self._normalize_for_matching(s) for s in re.split(r"(?<=[.!?])\s+", narrative_text)
            ]

            absence_markers = (
                "aucun document", "aucun extrait", "ne traite pas", "ne traite explicitement",
                "absence de couverture", "impossible de confirmer", "sans extrait",
                "ne contient aucun", "n'aborde pas", "pas couvert", "non couvert",
            )

            for term in key_terms:
                stems = self._term_stems(term)
                if not stems or not all(stem in table_text_norm for stem in stems):
                    continue  # term not evidenced in the comparison table at all

                denied = any(
                    all(stem in sentence for stem in stems)
                    and any(marker in sentence for marker in absence_markers)
                    for sentence in sentences_norm
                )
                if denied:
                    logger.warning(
                        f"Narrative consistency check: '{term}' present in comparison-table "
                        "excerpts but the synthesis narrative denies its coverage"
                    )
                    self._log_event(
                        "NARRATIVE_CONSISTENCY_WARNING",
                        {
                            "term": term,
                            "message": (
                                f"Le terme « {term} » apparaît dans un extrait RAG déjà cité "
                                "par le tableau comparatif, mais la synthèse narrative semble "
                                "en nier la couverture."
                            ),
                        },
                    )

        except Exception as e:
            logger.warning(f"Narrative consistency check failed (non-blocking): {e}")

    def _check_citation_grounding(
        self, synthesis: Optional[SynthesisResult], excerpts_by_index: dict[int, list[str]]
    ) -> None:
        """
        Best-effort post-generation guard (never blocks the report): for every [n]
        citation in the synthesis, checks that the claim it's attached to is
        semantically close to at least one excerpt actually shown for that [n] — not
        just that [n] is a valid bibliography entry. A citation number always "exists"
        (the LLM sees the full numbered bibliography regardless of excerpt coverage),
        so that alone proves nothing; this catches the two concrete ways attribution can
        go wrong: citing a paper for which NO excerpt was ever shown (the claim can only
        have come from the title/domain knowledge, not real text), or citing a paper
        whose shown excerpt is about a different topic than the claim (e.g. citing a
        metric-learning library's TransformerMixin excerpt for a claim about logistic
        regression — same doc_id, wrong subject).

        Also runs a complementary, more targeted check: cosine similarity on general
        sentence embeddings does NOT reliably catch a swapped subject inside an
        otherwise near-identical sentence template (measured empirically — "les metric
        learners héritent de TransformerMixin" vs "la régression logistique hérite de
        TransformerMixin" scores ~0.56, comfortably above CITATION_GROUNDING_THRESHOLD,
        because the two sentences share almost all their structural vocabulary). For
        each of the plan's key research terms (`_key_terms_from_plan`, same FR/EN
        cognate-stem matching as `_check_narrative_consistency`) that the claim is
        centered on, this checks whether that SPECIFIC term appears in at least one
        excerpt shown for the cited [n] — if the claim's core subject is entirely
        absent from every excerpt shown for that citation, that's a much more precise
        signal of "fact about A extended to subject B" than similarity alone.

        Logs one JSON-lines `CITATION_GROUNDING_WARNING` event per issue found; never
        raises, never alters the report.
        """
        try:
            if not synthesis:
                return

            manager: EmbeddingManager = self.vector_store.embedding_manager
            citation_re = re.compile(r"\[(\d+)\]")
            sections = {
                "corps_principal": synthesis.corps_principal or "",
                "tableau_comparatif": synthesis.tableau_comparatif or "",
                "tensions_et_limites": synthesis.tensions_et_limites or "",
                "directions_futures": synthesis.directions_futures or "",
            }
            key_terms = self._key_terms_from_plan()

            seen: set[tuple] = set()

            for section, text in sections.items():
                if not text.strip():
                    continue

                # Sentence splits for prose; newlines/pipes additionally split table
                # rows/cells in tableau_comparatif, which is Markdown syntax, not prose.
                pieces = re.split(r"(?<=[.!?])\s+|\n|\|", text)

                for piece in pieces:
                    cited = {int(n) for n in citation_re.findall(piece)}
                    if not cited:
                        continue

                    claim = citation_re.sub("", piece).strip(" -*|")
                    if len(claim) < 15:
                        continue  # too short to meaningfully embed (e.g. a bare header)
                    claim_norm = self._normalize_for_matching(claim)

                    for idx in cited:
                        dedup_key = (section, idx, claim[:50])
                        if dedup_key in seen:
                            continue
                        seen.add(dedup_key)

                        available = excerpts_by_index.get(idx, [])
                        if not available:
                            self._log_event(
                                "CITATION_GROUNDING_WARNING",
                                {
                                    "section": section,
                                    "citation": idx,
                                    "issue": "no_excerpt_shown",
                                    "claim": claim[:200],
                                    "message": (
                                        f"[{idx}] est cité mais aucun extrait pour ce papier "
                                        "n'a été montré au LLM de synthèse — l'affirmation ne "
                                        "peut pas être vérifiée contre un passage réel."
                                    ),
                                },
                            )
                            continue

                        # Targeted check: does the claim center on a specific research
                        # term (e.g. "logistic regression") that's entirely absent from
                        # every excerpt shown for this citation? Catches "fact about A
                        # silently extended to subject B" even when A/B sit in a near-
                        # identical sentence template that fools cosine similarity.
                        excerpts_norm = [self._normalize_for_matching(e) for e in available]
                        for term in key_terms:
                            stems = self._term_stems(term)
                            if not stems or not all(stem in claim_norm for stem in stems):
                                continue  # claim isn't centered on this term
                            if any(all(stem in ex for stem in stems) for ex in excerpts_norm):
                                continue  # at least one shown excerpt DOES cover it

                            logger.warning(
                                f"Citation grounding check: [{idx}] cited in '{section}' for "
                                f"a claim about '{term}', but no excerpt shown for [{idx}] "
                                "mentions that subject"
                            )
                            self._log_event(
                                "CITATION_GROUNDING_WARNING",
                                {
                                    "section": section,
                                    "citation": idx,
                                    "issue": "subject_mismatch",
                                    "term": term,
                                    "claim": claim[:200],
                                    "message": (
                                        f"[{idx}] est cité pour une affirmation sur « {term} », "
                                        f"mais aucun extrait montré pour [{idx}] ne mentionne ce "
                                        "sujet — probable extension d'un fait vrai sur un autre "
                                        "sujet de la même source vers celui de la question."
                                    ),
                                },
                            )

                        claim_emb = manager.embed_text(claim)
                        excerpt_matrix = manager.embed_texts(available)
                        similarities = EmbeddingManager.cosine_similarity_batch(claim_emb, excerpt_matrix)
                        best_score = float(max(similarities)) if len(similarities) else 0.0

                        if best_score < CITATION_GROUNDING_THRESHOLD:
                            logger.warning(
                                f"Citation grounding check: [{idx}] cited in '{section}' with "
                                f"low similarity ({best_score:.2f}) to its shown excerpts"
                            )
                            self._log_event(
                                "CITATION_GROUNDING_WARNING",
                                {
                                    "section": section,
                                    "citation": idx,
                                    "issue": "low_similarity",
                                    "similarity": round(best_score, 3),
                                    "claim": claim[:200],
                                    "message": (
                                        f"[{idx}] est cité mais le passage retenu ressemble peu "
                                        f"(similarité {best_score:.0%}) aux extraits montrés "
                                        "pour ce papier — attribution possiblement erronée."
                                    ),
                                },
                            )

        except Exception as e:
            logger.warning(f"Citation grounding check failed (non-blocking): {e}")

    def _check_comparison_table_duplication(self, synthesis: Optional[SynthesisResult]) -> None:
        """
        Best-effort post-generation guard (never blocks the report): flags a row of the
        LLM-written `tableau_comparatif` where two or more columns contain near-identical
        text. `compare_methods()` retrieves a genuinely distinct excerpt per (paper,
        criterion) pair (verified directly against the vector store — not the bug), so
        duplicated columns mean the Synthesizer reused the same summary across columns
        instead of writing column-specific content, or instead of honestly marking a
        column "*non couvert*" when it has nothing distinct for that axis.

        Logs one JSON-lines `COMPARISON_TABLE_DUPLICATION_WARNING` event per row with a
        collision; never raises, never alters the report.
        """
        try:
            if not synthesis or not (synthesis.tableau_comparatif or "").strip():
                return

            table_lines = [
                line for line in synthesis.tableau_comparatif.strip().split("\n")
                if line.strip().startswith("|")
            ]
            # Drop the header and the "|---|---|" separator row — only data rows matter.
            data_rows = [line for line in table_lines if not re.match(r"^\|[\s:|-]+\|$", line.strip())][1:]

            for row in data_rows:
                cells = [c.strip() for c in row.strip().strip("|").split("|")]
                if len(cells) < 3:
                    continue  # need at least a method column + 2 comparison columns

                method_label = cells[0]
                content_cells = [
                    re.sub(r"\[\d+\]", "", c).strip().lower()
                    for c in cells[1:]
                    if c.strip().lower() not in ("*non couvert*", "non couvert", "")
                ]

                counts: dict[str, int] = {}
                for text in content_cells:
                    if len(text) < 20:
                        continue  # too short for a duplicate match to be meaningful
                    counts[text] = counts.get(text, 0) + 1

                duplicated = next((t for t, n in counts.items() if n > 1), None)
                if duplicated:
                    logger.warning(
                        f"Comparison table duplication check: row '{method_label[:50]}' "
                        "repeats the same cell content across columns"
                    )
                    self._log_event(
                        "COMPARISON_TABLE_DUPLICATION_WARNING",
                        {
                            "method": method_label[:100],
                            "duplicated_text": duplicated[:200],
                            "message": (
                                f"La ligne « {method_label[:60]} » du tableau comparatif "
                                "répète le même contenu dans plusieurs colonnes — au moins "
                                "une colonne devrait probablement être « *non couvert* » "
                                "plutôt qu'une copie de l'autre."
                            ),
                        },
                    )

        except Exception as e:
            logger.warning(f"Comparison table duplication check failed (non-blocking): {e}")

    def _enrich_candidates_with_credibility(self, candidates: list[dict]) -> list[dict]:
        """
        Attach external citation count + venue to reading-list candidates (best-effort),
        so the recommender LLM can justify picks with real-world credibility while still
        being free to prioritize a niche, uncited paper when it fills a gap.

        Args:
            candidates: Candidate dicts with an 'arxiv_id' key

        Returns:
            The same candidates with 'external_citations'/'venue' added when available
        """
        arxiv_ids = [c["arxiv_id"] for c in candidates if c.get("arxiv_id")]
        credibility_result = tools_credibility.fetch_credibility(arxiv_ids)
        if not credibility_result["success"]:
            return candidates

        credibility_data = credibility_result["data"]
        for candidate in candidates:
            arxiv_id = candidate.get("arxiv_id", "")
            # NEVER clobber citation/venue data a candidate already carries (e.g. the
            # foundational OpenAlex papers, which have no arXiv id): doing so reset their
            # real 9000+ citations to 0 and sank them below recent arXiv preprints, so the
            # landmark paper never made the reading list. Only fill in arXiv papers.
            if not arxiv_id or candidate.get("external_citations"):
                continue
            info = credibility_data.get(arxiv_id)
            if info:
                candidate["external_citations"] = info.get("citation_count", 0)
                candidate["venue"] = info.get("venue", "")
                candidate["known_venue"] = info.get("known_venue", False)

        return candidates

    def _gather_adjacent_candidates(self, max_candidates: int = 6) -> list[dict]:
        """
        Broaden the search to adjacent topics (the plan's main angles) and return
        papers NOT already in the corpus — candidates for "papers you didn't ask
        for but might want". The LLM recommender decides which are relevant.

        Returns:
            List of {titre, abstract, arxiv_id, citations} dicts (deduplicated,
            excluding already-ingested papers)
        """
        if not self.session or not self.session.plan:
            return []

        angles = self.session.plan.main_angles[:3]
        seen_ids = {p["arxiv_id"] for p in self.session.bibliography}
        candidates: list[dict] = []

        for angle in angles:
            result = tools_search.arxiv_search(f"{self.session.question} {angle}", max_results=3)
            if not result["success"]:
                continue
            for paper in result["data"]["results"]:
                if paper["arxiv_id"] in seen_ids:
                    continue
                seen_ids.add(paper["arxiv_id"])
                candidates.append(
                    {
                        "titre": paper["titre"],
                        "abstract": paper["abstract"],
                        "arxiv_id": paper["arxiv_id"],
                        "citations": 0,
                        "connexe": True,
                    }
                )
                if len(candidates) >= max_candidates:
                    return candidates

        return candidates

    def _gather_influential_candidates(self, limit: int = 8) -> list[dict]:
        """
        Collect the foundational / most-cited papers of the field as reading-list
        candidates, from TWO complementary signals:

        1. The corpus's own most-cited references (aller-retour n°3 signal): the papers
           that the works we actually read cite the most ARE the foundational ones, by
           definition — and this finds landmark papers whose title doesn't contain the
           query keyword (e.g. "Attention Is All You Need" for a "transformers" search,
           which a keyword search can never surface). Each is resolved via OpenAlex to a
           real record with citation count + venue + link.
        2. An OpenAlex topic search, for breadth (works great for unambiguous topics).
        """
        if not self.session or not ENABLE_CREDIBILITY_SCORING:
            return []

        seen = {(p.get("arxiv_id") or p.get("titre", "").lower()) for p in self.session.bibliography}
        candidates: list[dict] = []

        def _add(paper: dict, corpus_cites: int = 0) -> None:
            key = paper.get("arxiv_id") or (paper.get("titre") or "").lower()
            if not key or key in seen:
                return
            seen.add(key)
            candidates.append(
                {
                    "titre": paper["titre"],
                    "abstract": paper.get("abstract", ""),
                    "arxiv_id": paper.get("arxiv_id", ""),
                    "url": paper.get("url", ""),
                    "external_citations": paper.get("external_citations", 0),
                    "venue": paper.get("venue", ""),
                    "known_venue": paper.get("known_venue", False),
                    "corpus_citations": corpus_cites,
                    "citations": corpus_cites,
                    "influential": True,
                }
            )

        # (1) Foundational papers = most-cited references across the corpus we read.
        if self.session.references_by_doc:
            counts = tools_citations.count_citations(self.session.references_by_doc)
            top_refs = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
            for ref_title, corpus_cites in top_refs[:6]:
                if corpus_cites < 2 or len(ref_title) < 8:
                    continue
                resolved = tools_credibility.search_influential_papers(ref_title, limit=1)
                if resolved["success"] and resolved["data"]["papers"]:
                    _add(resolved["data"]["papers"][0], corpus_cites=corpus_cites)

        # (2) OpenAlex topic search for breadth.
        topic = tools_credibility.search_influential_papers(self.session.question, limit=limit)
        if topic["success"]:
            for paper in topic["data"]["papers"]:
                _add(paper)

        if candidates:
            self._log_event(
                "INFLUENTIAL_PAPERS_FOUND",
                {"count": len(candidates), "top": [c["titre"] for c in candidates[:3]]},
            )
        return candidates

    def _attach_reading_list_urls(self, reading_list: list[dict], candidates: list[dict]) -> list[dict]:
        """
        Re-attach a working web link to each reading-list item by matching it back to its
        candidate (by arXiv id, else by title), so non-ArXiv papers still get a clickable
        link and the URL never depends on the LLM echoing it correctly.
        """
        by_arxiv = {c["arxiv_id"]: c for c in candidates if c.get("arxiv_id")}
        by_title = {(c.get("titre") or "").strip().lower(): c for c in candidates}
        for item in reading_list or []:
            match = by_arxiv.get(item.get("arxiv_id", "")) or by_title.get(
                (item.get("titre") or "").strip().lower()
            )
            if match:
                item["url"] = match.get("url") or item.get("url", "")
                item.setdefault("venue", match.get("venue", ""))
                item.setdefault("external_citations", match.get("external_citations", 0))
        return reading_list

    def _log_event(self, event_type: str, data: dict[str, Any]) -> None:
        """
        Log structured event to JSON lines file (drives the Streamlit live view).

        Args:
            event_type: Type of event (e.g., PLANNING_COMPLETE)
            data: Event data
        """
        try:
            event = {
                "timestamp": datetime.now().isoformat(),
                "event": event_type,
                "data": data,
            }

            log_file = LOGS_DIR / "orchestrator.jsonl"
            with open(log_file, "a") as f:
                f.write(json.dumps(event) + "\n")

        except Exception as e:
            logger.error(f"Failed to log event: {e}")

    def get_session_summary(self) -> dict[str, Any]:
        """
        Get summary of current session.

        Returns:
            Summary dictionary
        """
        if not self.session:
            return {"status": "no_session"}

        return {
            "status": "active" if not self.session.end_time else "complete",
            "question": self.session.question,
            "tours_completed": len(self.session.tours),
            "papers_ingested": len(self.session.bibliography),
            "final_coverage": self.session.tours[-1].coverage_after
            if self.session.tours
            else 0,
            "elapsed_time": (
                datetime.fromisoformat(self.session.end_time or datetime.now().isoformat())
                - datetime.fromisoformat(self.session.start_time)
            ).total_seconds()
            if self.session.end_time
            else None,
        }


def main() -> None:
    """CLI entry point: run a full research session on a given question."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="DeepScholar research agent")
    parser.add_argument("--question", required=True, help="Scientific research question")
    parser.add_argument("--max-tours", type=int, default=MAX_TOURS)
    parser.add_argument("--coverage-threshold", type=float, default=SEUIL_COUVERTURE)
    args = parser.parse_args()

    orchestrator = Orchestrator(max_tours=args.max_tours, coverage_threshold=args.coverage_threshold)
    result = orchestrator.run(args.question)

    if not result["success"]:
        print(f"❌ Research failed: {result['error']}")
        raise SystemExit(1)

    session: ResearchSession = result["session"]
    print(f"\n✅ Research complete in {len(session.tours)} tour(s)")
    print(f"   Papers ingested: {len(session.bibliography)}")
    if session.report_pdf_path:
        print(f"   Report: {session.report_pdf_path}")


if __name__ == "__main__":
    main()
