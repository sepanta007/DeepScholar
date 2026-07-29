#!/usr/bin/env python3
"""Pre-configured, timed demo runs for the DeepScholar pitch.

Usage:
    python scripts/run_demo.py --preset 1
    python scripts/run_demo.py --preset 2
    python scripts/run_demo.py --question "Your own question"
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.orchestrator import Orchestrator, ResearchSession

PRESETS = {
    1: "Compare GraphRAG, RAPTOR et Self-RAG en 2025",
    2: "Quelles sont les meilleures méthodes de RAG pour les questions multi-hop ?",
}


def print_section(title: str) -> None:
    print(f"\n{'=' * 70}\n  {title}\n{'=' * 70}\n")


def run(question: str, max_tours: int, coverage_threshold: float) -> None:
    print_section("DEEPSCHOLAR — DEMO RUN")
    print(f"Question : {question}")
    print(f"Budget   : max_tours={max_tours}, coverage_threshold={coverage_threshold:.0%}\n")

    orchestrator = Orchestrator(max_tours=max_tours, coverage_threshold=coverage_threshold)

    start = time.monotonic()
    result = orchestrator.run(question)
    elapsed = time.monotonic() - start

    if not result["success"]:
        print(f"\n❌ Échec : {result['error']}")
        raise SystemExit(1)

    session: ResearchSession = result["session"]

    print_section("RÉSULTAT")
    print(f"⏱️  Durée totale        : {elapsed:.1f}s")
    print(f"🔁 Tours effectués     : {len(session.tours)}")
    print(f"📄 Papiers ingérés     : {len(session.bibliography)}")
    if session.tours:
        print(f"📊 Couverture finale   : {session.tours[-1].coverage_after:.0%}")
    if session.citation_graph_path:
        print(f"🕸️  Graphe de citations : {session.citation_graph_path}")
    if session.report_pdf_path:
        print(f"📑 Rapport PDF         : {session.report_pdf_path}")

    for i, tour in enumerate(session.tours, 1):
        verdict = tour.critic_verdict or {}
        print(f"\n   Tour {i}: {tour.papers_ingested} papiers, "
              f"couverture={tour.coverage_after:.0%}, décision={verdict.get('decision', '?')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a pre-configured DeepScholar demo")
    parser.add_argument("--preset", type=int, choices=sorted(PRESETS), help="Preset question number")
    parser.add_argument("--question", type=str, help="Custom research question (overrides --preset)")
    parser.add_argument("--max-tours", type=int, default=3, help="Kept low (2-3) to fit the pitch timing")
    parser.add_argument("--coverage-threshold", type=float, default=0.75)
    args = parser.parse_args()

    if args.question:
        question = args.question
    elif args.preset:
        question = PRESETS[args.preset]
    else:
        parser.error("Provide --preset {1,2} or --question")
        return

    run(question, args.max_tours, args.coverage_threshold)


if __name__ == "__main__":
    main()
