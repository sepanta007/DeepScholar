"""Researcher — native Claude tool-calling loop for the Act phase of a research tour.

Unlike the Planner/Critic/Synthesizer (plain JSON-generation calls: the LLM writes structured
text, Python decides what to do with it), this is a genuine agentic tool-use loop: the LLM is
given a menu of concrete tools (search_arxiv, search_web, follow_citation, finish_tour) via the
Anthropic API's native `tools=` parameter, and decides — turn after turn, reacting to each real
tool result before choosing the next action — WHICH tool to call, WITH WHAT arguments, and WHEN
to stop. The orchestrator supplies the actual side-effecting implementations (search + ingest);
this module only owns the tool-calling mechanics.
"""
import json
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from anthropic import Anthropic

from src.agent.prompts import PromptManager
from src.config import ANTHROPIC_API_KEY, CHEAP_MODEL, MAX_TOOL_CALLS_PER_TOUR

logger = logging.getLogger(__name__)

FINISH_TOOL = "finish_tour"

_SEARCH_ARXIV_SCHEMA = {
    "name": "search_arxiv",
    "description": (
        "Cherche des papiers scientifiques sur ArXiv avec une requête de mots-clés techniques "
        "EN ANGLAIS. Les papiers jugés pertinents sont automatiquement téléchargés, lus et "
        "ajoutés à la mémoire du corpus."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Requête de recherche ArXiv, en anglais, mots-clés techniques "
                    "(pas une phrase complète)."
                ),
            }
        },
        "required": ["query"],
    },
}

_SEARCH_WEB_SCHEMA = {
    "name": "search_web",
    "description": (
        "Cherche sur le web (blogs techniques, benchmarks, Papers With Code) via Tavily. "
        "Utile pour des résultats chiffrés récents qu'ArXiv ne couvre pas."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Requête de recherche web, termes techniques."}
        },
        "required": ["query"],
    },
}

_FOLLOW_CITATION_SCHEMA = {
    "name": "follow_citation",
    "description": (
        "Recherche sur ArXiv un papier précis, cité plusieurs fois par des sources déjà lues "
        "mais absent du corpus, pour l'ingérer s'il est pertinent. N'utilise ce tool QUE pour "
        "un titre listé explicitement dans les candidats fournis dans le contexte, jamais un "
        "titre inventé."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Titre exact du papier candidat à rechercher."}
        },
        "required": ["title"],
    },
}

_FINISH_SCHEMA = {
    "name": FINISH_TOOL,
    "description": (
        "Termine la phase de recherche de ce tour : plus aucune action supplémentaire n'est "
        "nécessaire pour l'instant (budget suffisant déjà dépensé, ou rien de pertinent à "
        "chercher de plus)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "raison": {"type": "string", "description": "Justification courte, en français."}
        },
        "required": [],
    },
}


def build_tool_schemas(enable_web: bool, enable_citation_follow: bool) -> list[dict]:
    """Assemble the tool menu offered to the LLM this tour — never advertise a disabled tool."""
    schemas = [_SEARCH_ARXIV_SCHEMA]
    if enable_web:
        schemas.append(_SEARCH_WEB_SCHEMA)
    if enable_citation_follow:
        schemas.append(_FOLLOW_CITATION_SCHEMA)
    schemas.append(_FINISH_SCHEMA)
    return schemas


@dataclass
class ToolAction:
    """One executed tool call, kept for the debug trail (logged by the orchestrator)."""

    tool: str
    input: dict
    output: Optional[dict]
    reasoning: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {"tool": self.tool, "input": self.input, "output": self.output, "reasoning": self.reasoning}


def _summarize_for_llm(result: dict) -> str:
    """Compact JSON so tool results stay cheap to feed back into the conversation."""
    try:
        return json.dumps(result, ensure_ascii=False)[:1500]
    except TypeError:
        return str(result)[:1500]


class Researcher:
    """Runs one tour's Act phase as a genuine tool-calling loop (the LLM picks tool + args)."""

    def __init__(self, api_key: str = ANTHROPIC_API_KEY) -> None:
        """
        Initialize the researcher.

        Args:
            api_key: Anthropic API key
        """
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        self.client = Anthropic(api_key=api_key)
        self.model = CHEAP_MODEL  # centralized in config.py (Haiku 4.5)
        logger.info(f"Initialized Researcher with model {self.model}")

    def run_tour(
        self,
        context: str,
        executors: dict[str, Callable[[dict], dict]],
        enable_web: bool,
        enable_citation_follow: bool,
        max_tool_calls: int = MAX_TOOL_CALLS_PER_TOUR,
    ) -> dict[str, bool | list | str | None]:
        """
        Run the tool-calling loop for one tour: the LLM sees `context` (this tour's
        situation — plan angles on tour 1, the previous Critic verdict afterwards),
        picks tools from `executors` with whatever arguments it decides, observes each
        real result, and decides the next action until it calls finish_tour (or the
        budget/round-trip cap forces a stop).

        Args:
            context: French description of the tour's situation, built by the orchestrator.
            executors: {tool_name: callable(input_dict) -> result_dict} — the actual
                side-effecting implementations (search + ingest), owned by the caller.
            enable_web: whether search_web is offered at all (needs TAVILY_API_KEY).
            enable_citation_follow: whether follow_citation is offered at all (needs at
                least one already-ingested paper's references to chase).
            max_tool_calls: hard cap on concrete (non-finish) tool invocations this tour.

        Returns:
            {success, actions: [ToolAction.to_dict(), ...], error}. On any API failure,
            returns success=False with whatever actions already completed — never raises
            (a Researcher failure costs this tour's Act phase, never the whole session).
        """
        tools = build_tool_schemas(enable_web, enable_citation_follow)
        system_prompt, user_prompt = PromptManager.get_researcher_prompt(context)
        messages: list[dict] = [{"role": "user", "content": user_prompt}]
        actions: list[ToolAction] = []
        calls_made = 0

        try:
            # +2 round-trips of headroom over max_tool_calls: a single turn can emit more
            # than one tool_use block, and one extra round-trip lets the model see the
            # budget-exhausted message and call finish_tour cleanly instead of the
            # conversation being cut off mid-thought.
            for _ in range(max_tool_calls + 2):
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=1024,
                    system=system_prompt,
                    tools=tools,
                    messages=messages,
                    timeout=30.0,
                )
                messages.append({"role": "assistant", "content": response.content})

                tool_uses = [b for b in response.content if b.type == "tool_use"]
                reasoning = " ".join(b.text for b in response.content if b.type == "text").strip()

                if not tool_uses:
                    break  # the model produced only text: treat as an implicit stop

                tool_results = []
                should_stop = False
                for block in tool_uses:
                    if block.name == FINISH_TOOL:
                        should_stop = True
                        actions.append(
                            ToolAction(tool=FINISH_TOOL, input=block.input, output=None, reasoning=reasoning)
                        )
                        tool_results.append(
                            {"type": "tool_result", "tool_use_id": block.id, "content": "Tour terminé."}
                        )
                        continue

                    if calls_made >= max_tool_calls:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": "Budget d'actions épuisé pour ce tour — appelle finish_tour.",
                            }
                        )
                        continue

                    executor = executors.get(block.name)
                    if executor is None:
                        result = {"error": f"Outil inconnu: {block.name}"}
                    else:
                        try:
                            result = executor(block.input)
                        except Exception as exc:  # an executor must never kill the loop
                            logger.error(f"Executor '{block.name}' failed: {exc}", exc_info=True)
                            result = {"error": str(exc)}

                    calls_made += 1
                    actions.append(
                        ToolAction(tool=block.name, input=block.input, output=result, reasoning=reasoning)
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": _summarize_for_llm(result),
                        }
                    )

                messages.append({"role": "user", "content": tool_results})
                if should_stop:
                    break
            else:
                logger.info("Researcher loop hit its round-trip cap without an explicit finish_tour")

            return {"success": True, "actions": [a.to_dict() for a in actions], "error": None}

        except Exception as e:
            error_msg = f"Researcher tool loop failed: {str(e)}"
            logger.error(error_msg)
            return {"success": False, "actions": [a.to_dict() for a in actions], "error": error_msg}
