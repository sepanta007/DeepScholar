"""Final report synthesis — writes the narrative body of the report, in French.

Distinguishes two modes (decided by the LLM itself, never hardcoded):
- "reponse_directe": the question calls for a precise answer, stated explicitly upfront.
- "revue_etat_de_l_art": the question is a survey/state-of-the-art request, citing every
  relevant paper in the corpus.

In both cases the synthesis must surface contradictions/tensions/disparities between the
question and what the corpus actually covers, and propose concrete future research directions.
"""
import logging
import re
from dataclasses import dataclass
from typing import Literal

from anthropic import Anthropic

from src.agent.prompts import PromptManager, extract_json
from src.config import ANTHROPIC_API_KEY, CHEAP_MODEL

logger = logging.getLogger(__name__)

# Best-effort internal-coherence check (see detect_citation_contradictions).
_CITE_RE = re.compile(r"\[(\d+)\]")
# Phrasings that assert an absence / negation of coverage.
_ABSENCE_MARKERS = (
    "aucun", "aucune", "ne documente", "n'est pas", "ne sont pas", "absent", "absence",
    "manque", "pas de ", "sans ", "n'existe", "ne permet pas", "non couvert", "ne précise",
    "ne mentionne", "insuffis", "ne couvre", "n'apparait", "n'apparaît", "ne fournit",
    "ne détaille", "n'aborde", "ne traite pas", "ne spécifie",
)


def _split_sentences(text: str) -> list[str]:
    """Naive sentence splitter (best-effort — heuristic only)."""
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text or "")
    return [p.strip() for p in parts if p.strip()]


def _has_absence_marker(sentence: str) -> bool:
    s = sentence.lower()
    return any(m in s for m in _ABSENCE_MARKERS)


def _content_words(sentence: str) -> set[str]:
    """Content words (>=5 letters) used to check two sentences discuss the same topic."""
    return set(re.findall(r"[a-zàâäéèêëïîôöùûüç]{5,}", sentence.lower()))


def detect_citation_contradictions(synthesis: "SynthesisResult") -> list[dict]:
    """
    Best-effort, NON-BLOCKING detector of internal contradictions in the synthesis.

    Flags cases where the SAME citation [n] is used affirmatively in the body
    (corps_principal / tableau_comparatif) and, in "tensions_et_limites", to assert
    the ABSENCE of the very thing the body claimed — on an overlapping topic (>=2
    shared content words). This is a heuristic for human review, not a classifier;
    it never raises and never blocks report generation.

    Returns:
        List of {citation, affirmation_corps, negation_tensions, mots_communs} flags.
    """
    flags: list[dict] = []
    try:
        body_text = f"{synthesis.corps_principal or ''}\n{synthesis.tableau_comparatif or ''}"
        tensions_text = synthesis.tensions_et_limites or ""

        body_by_cite: dict[str, list[str]] = {}
        for sentence in _split_sentences(body_text):
            if _has_absence_marker(sentence):
                continue  # only affirmative body statements can contradict an absence claim
            for n in set(_CITE_RE.findall(sentence)):
                body_by_cite.setdefault(n, []).append(sentence)

        for tension_sentence in _split_sentences(tensions_text):
            if not _has_absence_marker(tension_sentence):
                continue  # a tension sentence must assert an absence to be a contradiction
            tension_words = _content_words(tension_sentence)
            for n in set(_CITE_RE.findall(tension_sentence)):
                for body_sentence in body_by_cite.get(n, []):
                    shared = tension_words & _content_words(body_sentence)
                    if len(shared) >= 2:  # same [n] + overlapping topic -> likely same fact
                        flags.append(
                            {
                                "citation": f"[{n}]",
                                "affirmation_corps": body_sentence[:240],
                                "negation_tensions": tension_sentence[:240],
                                "mots_communs": sorted(shared)[:8],
                            }
                        )
    except Exception as e:  # never let a coherence check break report generation
        logger.debug(f"detect_citation_contradictions failed: {e}")
    return flags


@dataclass
class SynthesisResult:
    """The LLM-written narrative body of the final report."""

    mode: Literal["reponse_directe", "revue_etat_de_l_art"]
    titre_section_principale: str
    corps_principal: str
    tableau_comparatif: str
    tensions_et_limites: str
    directions_futures: str

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "mode": self.mode,
            "titre_section_principale": self.titre_section_principale,
            "corps_principal": self.corps_principal,
            "tableau_comparatif": self.tableau_comparatif,
            "tensions_et_limites": self.tensions_et_limites,
            "directions_futures": self.directions_futures,
        }


class Synthesizer:
    """Writes the final report's narrative sections from RAG-grounded excerpts."""

    def __init__(self, api_key: str = ANTHROPIC_API_KEY) -> None:
        """
        Initialize the synthesizer.

        Args:
            api_key: Anthropic API key
        """
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        self.client = Anthropic(api_key=api_key)
        self.model = CHEAP_MODEL  # centralized in config.py (Haiku 4.5)
        logger.info(f"Initialized Synthesizer with model {self.model}")

    def synthesize(
        self,
        question: str,
        bibliography_index: str,
        excerpts: str,
        gaps: list[str],
        contradictions: list[str],
    ) -> dict[str, bool | SynthesisResult | str | None]:
        """
        Write the narrative synthesis of the final report.

        Args:
            question: Original research question
            bibliography_index: Numbered bibliography ("[1] Titre — Auteurs (Année)", one per line)
            excerpts: RAG passages already tagged with their [n] citation and page
            gaps: Coverage gaps identified by the Critic across the session
            contradictions: Contradictions identified by the Critic across the session

        Returns:
            Status dict with {success, synthesis, error}
        """
        if not question or not question.strip():
            return {"success": False, "synthesis": None, "error": "Empty question"}

        try:
            system_prompt, user_prompt = PromptManager.get_synthesizer_prompt(
                question=question,
                bibliography_index=bibliography_index,
                excerpts=excerpts,
                gaps="\n".join(f"- {g}" for g in gaps),
                contradictions="\n".join(f"- {c}" for c in contradictions),
            )

            message = self.client.messages.create(
                model=self.model,
                # The final report is long (narrative + table + tensions + future work);
                # 2400 tokens truncated the JSON mid-value → parse failure → the dreaded
                # "synthesis not generated" mechanical fallback. Give it room to finish.
                max_tokens=6000,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                timeout=90.0,
            )
            if message.stop_reason == "max_tokens":
                logger.warning("Synthesis hit max_tokens — JSON may be truncated; will attempt repair")

            response_text = message.content[0].text
            data = extract_json(response_text)
            if data is None:
                return {"success": False, "synthesis": None, "error": "Invalid JSON in response"}

            mode = data.get("mode", "revue_etat_de_l_art")
            if mode not in ("reponse_directe", "revue_etat_de_l_art"):
                mode = "revue_etat_de_l_art"

            synthesis = SynthesisResult(
                mode=mode,  # type: ignore
                titre_section_principale=data.get("titre_section_principale", "Synthèse"),
                corps_principal=data.get("corps_principal", ""),
                tableau_comparatif=data.get("tableau_comparatif", ""),
                tensions_et_limites=data.get("tensions_et_limites", ""),
                directions_futures=data.get("directions_futures", ""),
            )

            logger.info(f"Synthesis complete: mode={synthesis.mode}")
            return {"success": True, "synthesis": synthesis, "error": None}

        except Exception as e:
            error_msg = f"Synthesis failed: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "synthesis": None, "error": error_msg}
