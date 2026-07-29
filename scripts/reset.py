#!/usr/bin/env python3
"""Reset DeepScholar's local runtime state.

By default clears the vector memory (ChromaDB) and the event log — enough to
start a fresh research session. Use --all to also delete downloaded PDFs and
generated reports. Also clears a stale run lock left by a killed process.

Usage:
    python scripts/reset.py            # memory + logs
    python scripts/reset.py --all      # + papers + reports
    python scripts/reset.py --yes      # skip confirmation
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent import runlock
from src.config import CHROMA_DB_PATH, LOGS_DIR, PAPERS_DIR, REPORTS_DIR


def _wipe(path: Path, recreate: bool = True) -> None:
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
    if recreate:
        path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset DeepScholar runtime state")
    parser.add_argument("--all", action="store_true", help="Also delete PDFs and reports")
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    args = parser.parse_args()

    # Refuse to wipe the DB out from under a running agent.
    if runlock.LOCK_FILE.exists():
        try:
            pid = int(runlock.LOCK_FILE.read_text().strip())
        except (ValueError, OSError):
            pid = -1
        if pid > 0 and runlock._pid_alive(pid):
            print(f"⚠️  Un agent tourne encore (PID {pid}). Ferme-le d'abord.")
            raise SystemExit(1)

    targets = ["mémoire vectorielle (data/chroma_db)", "logs (data/logs)"]
    if args.all:
        targets += ["PDFs (data/papers)", "rapports (data/reports)"]

    print("Cette commande va SUPPRIMER :")
    for t in targets:
        print(f"  - {t}")

    if not args.yes:
        ans = input("Continuer ? [y/N] ").strip().lower()
        if ans not in ("y", "yes", "o", "oui"):
            print("Annulé.")
            return

    _wipe(CHROMA_DB_PATH)
    _wipe(LOGS_DIR)
    if args.all:
        _wipe(PAPERS_DIR)
        _wipe(REPORTS_DIR)

    # Clear any stale lock file.
    runlock.LOCK_FILE.unlink(missing_ok=True)

    print("✅ Reset terminé." + ("" if args.all else " (PDFs/rapports conservés — --all pour tout effacer)"))


if __name__ == "__main__":
    main()
