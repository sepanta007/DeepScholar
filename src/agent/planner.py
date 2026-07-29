"""Research planning — decompose questions into actionable search strategies."""
import logging
from dataclasses import dataclass
from typing import Optional

from anthropic import Anthropic

from src.agent.prompts import PromptManager, extract_json
from src.config import ANTHROPIC_API_KEY, CHEAP_MODEL

logger = logging.getLogger(__name__)


@dataclass
class SubQuestion:
    """A sub-question with associated search keywords."""

    question: str
    keywords: list[str]


@dataclass
class ResearchPlan:
    """A complete research plan decomposed from an initial question."""

    original_question: str
    main_angles: list[str]
    sub_questions: list[SubQuestion]
    search_strategy: str

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "original_question": self.original_question,
            "main_angles": self.main_angles,
            "sub_questions": [
                {"question": sq.question, "keywords": sq.keywords}
                for sq in self.sub_questions
            ],
            "search_strategy": self.search_strategy,
        }


class Planner:
    """Decomposes research questions into concrete research plans."""

    def __init__(self, api_key: str = ANTHROPIC_API_KEY) -> None:
        """
        Initialize the planner.

        Args:
            api_key: Anthropic API key
        """
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        self.client = Anthropic(api_key=api_key)
        self.model = CHEAP_MODEL  # centralized in config.py (Haiku 4.5)
        logger.info(f"Initialized Planner with model {self.model}")

    def plan(
        self, question: str, max_retries: int = 2
    ) -> dict[str, bool | ResearchPlan | str | None]:
        """
        Decompose a research question into a plan.

        A failure here is far more costly than a Critic or Synthesizer failure: the
        Critic already tolerates its own failure gracefully (skips just that one tour,
        `orchestrator.run()`'s loop `continue`s), but the Planner runs ONCE at the very
        start and its result is unconditionally required — an occasional JSON-formatting
        hiccup from the LLM used to kill the ENTIRE research session (2-3 minutes of
        work) before a single tour ran. Retrying a couple of times before giving up is
        cheap (same fast/cheap model, no prompt change needed) and turns a rare
        transient hiccup back into a non-event, consistent with the project's general
        "tools must handle their own errors, the agent decides whether to route around
        them" philosophy (see CLAUDE.md).

        Args:
            question: Scientific question to decompose
            max_retries: Extra attempts after the first on invalid JSON or a transient
                API error (timeout, network) — NOT on a genuinely empty question

        Returns:
            Status dict with {success, plan, error}
        """
        if not question or not question.strip():
            return {"success": False, "plan": None, "error": "Empty question"}

        last_error = "Unknown error"
        for attempt in range(1, max_retries + 2):
            try:
                system_prompt, user_prompt = PromptManager.get_planner_prompt(question)

                message = self.client.messages.create(
                    model=self.model,
                    max_tokens=500,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                    timeout=30.0,
                )

                response_text = message.content[0].text

                plan_data = extract_json(response_text)
                if plan_data is None:
                    last_error = "Invalid JSON in response"
                    logger.warning(
                        f"Planner attempt {attempt}/{max_retries + 1}: invalid JSON, "
                        f"{'retrying' if attempt <= max_retries else 'giving up'}"
                    )
                    continue

                # Validate and build ResearchPlan
                sub_questions = [
                    SubQuestion(
                        question=sq["question"],
                        keywords=sq.get("keywords", []),
                    )
                    for sq in plan_data.get("sub_questions", [])
                ]

                plan = ResearchPlan(
                    original_question=question,
                    main_angles=plan_data.get("main_angles", []),
                    sub_questions=sub_questions,
                    search_strategy=plan_data.get("search_strategy", ""),
                )

                logger.info(
                    f"Planned research with {len(sub_questions)} sub-questions"
                    + (f" (attempt {attempt})" if attempt > 1 else "")
                )
                return {"success": True, "plan": plan, "error": None}

            except Exception as e:
                last_error = f"Planning failed: {str(e)}"
                logger.warning(
                    f"Planner attempt {attempt}/{max_retries + 1} raised: {e}"
                    + (" — retrying" if attempt <= max_retries else " — giving up")
                )

        logger.error(f"Planner failed after {max_retries + 1} attempts: {last_error}")
        return {"success": False, "plan": None, "error": last_error}

    def get_all_search_queries(self, plan: ResearchPlan) -> list[str]:
        """
        Extract all search queries from a research plan.

        Args:
            plan: ResearchPlan object

        Returns:
            List of search queries (one per sub-question's keywords)
        """
        queries = []
        for sq in plan.sub_questions:
            # Create one query per sub-question (join keywords)
            if sq.keywords:
                query = " ".join(sq.keywords)
                queries.append(query)
            else:
                # Fall back to sub-question text
                queries.append(sq.question)

        return queries
