"""Research quality evaluation — assess coverage and decide on continuation."""
import logging
from dataclasses import dataclass
from typing import Literal

from anthropic import Anthropic

from src.agent.prompts import PromptManager, extract_json
from src.config import ANTHROPIC_API_KEY, CHEAP_MODEL, SEUIL_COUVERTURE

logger = logging.getLogger(__name__)


@dataclass
class CriticVerdict:
    """Critic's assessment of research coverage and next steps."""

    couverture: float
    coverage_breakdown: dict[str, float]
    trous: list[str]
    contradictions: list[str]
    nouvelles_requetes: list[str]
    justification: str
    decision: Literal["CONTINUER", "SYNTHETISER"]

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "couverture": self.couverture,
            "coverage_breakdown": self.coverage_breakdown,
            "trous": self.trous,
            "contradictions": self.contradictions,
            "nouvelles_requetes": self.nouvelles_requetes,
            "justification": self.justification,
            "decision": self.decision,
        }


class Critic:
    """Evaluates research coverage and decides on continuation vs synthesis."""

    def __init__(self, api_key: str = ANTHROPIC_API_KEY) -> None:
        """
        Initialize the critic.

        Args:
            api_key: Anthropic API key
        """
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        self.client = Anthropic(api_key=api_key)
        self.model = CHEAP_MODEL  # centralized in config.py (Haiku 4.5)
        logger.info(f"Initialized Critic with model {self.model}")

    def evaluate(
        self,
        papers_summary: str,
        coverage_summary: str,
        main_angles: str,
        coverage_threshold: float = SEUIL_COUVERTURE,
    ) -> dict[str, bool | CriticVerdict | str | None]:
        """
        Evaluate research coverage and decide next steps.

        Args:
            papers_summary: Summary of papers retrieved so far
            coverage_summary: Summary of topics covered
            main_angles: Main research angles
            coverage_threshold: Minimum coverage for synthesis (default 0.8)

        Returns:
            Status dict with {success, verdict, error}
        """
        if not papers_summary or not coverage_summary:
            return {
                "success": False,
                "verdict": None,
                "error": "Missing coverage information",
            }

        try:
            system_prompt, user_prompt = PromptManager.get_critic_prompt(
                papers_summary, coverage_summary, main_angles, coverage_threshold
            )

            message = self.client.messages.create(
                model=self.model,
                # coverage_summary now includes this tour's own queries as extra
                # probes (see orchestrator._coverage_probes), not just the 3 static
                # main_angles — measured empirically to occasionally push the model
                # past 400 output tokens (stop_reason="max_tokens", truncated/invalid
                # JSON) even though a typical response is ~350-360 tokens. 600 gives
                # comfortable headroom without the corpus-level scoping this contract
                # otherwise has no reason to lack.
                max_tokens=600,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                timeout=30.0,
            )

            response_text = message.content[0].text

            verdict_data = extract_json(response_text)
            if verdict_data is None:
                return {
                    "success": False,
                    "verdict": None,
                    "error": "Invalid JSON in response",
                }

            # Validate decision field
            decision = verdict_data.get("decision", "CONTINUER").upper()
            if decision not in ["CONTINUER", "SYNTHETISER"]:
                decision = "CONTINUER"

            # Build verdict
            verdict = CriticVerdict(
                couverture=float(verdict_data.get("couverture", 0.5)),
                coverage_breakdown=verdict_data.get("coverage_breakdown", {}),
                trous=verdict_data.get("trous", []),
                contradictions=verdict_data.get("contradictions", []),
                nouvelles_requetes=verdict_data.get("nouvelles_requetes", []),
                justification=verdict_data.get("justification", ""),
                decision=decision,  # type: ignore
            )

            # Auto-decide if coverage is high enough
            if verdict.couverture >= coverage_threshold:
                verdict.decision = "SYNTHETISER"

            logger.info(
                f"Critic evaluation: coverage={verdict.couverture:.2f}, "
                f"decision={verdict.decision}, gaps={len(verdict.trous)}"
            )

            return {"success": True, "verdict": verdict, "error": None}

        except Exception as e:
            error_msg = f"Critique failed: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "verdict": None, "error": error_msg}

    @staticmethod
    def should_continue(
        verdict: CriticVerdict, max_tours: int, current_tour: int
    ) -> bool:
        """
        Decide whether to continue searching based on verdict and constraints.

        Args:
            verdict: CriticVerdict from evaluation
            max_tours: Maximum number of research tours
            current_tour: Current tour number (1-indexed)

        Returns:
            True if should continue, False if should synthesize
        """
        # Hard stop at max tours
        if current_tour >= max_tours:
            return False

        # If critic says synthesize, stop
        if verdict.decision == "SYNTHETISER":
            return False

        # Otherwise continue
        return True
