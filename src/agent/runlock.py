"""PID-based run lock preventing two DeepScholar agents from running at once.

ChromaDB is backed by SQLite, which cannot be safely shared by two writing
processes. Running `run_demo.py` and the Streamlit UI simultaneously would make
them fight over `data/chroma_db` (and the shared event log). This lock makes the
second agent fail fast with a clear message instead of corrupting/locking state.

The lock is self-healing: a stale lock left by a killed process (dead PID) is
detected and overwritten.
"""
import os
from pathlib import Path

from src.config import DATA_DIR

LOCK_FILE: Path = DATA_DIR / ".agent.lock"


class AgentBusyError(RuntimeError):
    """Raised when another DeepScholar agent already holds the run lock."""


def _pid_alive(pid: int) -> bool:
    """Return True if a process with this PID currently exists."""
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def acquire() -> None:
    """
    Acquire the run lock, or raise AgentBusyError if another live agent holds it.

    A lock file containing a dead PID (killed process) is treated as free.
    """
    if LOCK_FILE.exists():
        try:
            pid = int(LOCK_FILE.read_text().strip())
        except (ValueError, OSError):
            pid = -1
        if pid > 0 and pid != os.getpid() and _pid_alive(pid):
            raise AgentBusyError(
                f"Un autre agent DeepScholar tourne déjà (PID {pid}). "
                "Ne lance pas run_demo.py et l'UI Streamlit en même temps — "
                "ferme l'autre, ou lance `python scripts/reset.py` si c'est un verrou fantôme."
            )
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOCK_FILE.write_text(str(os.getpid()))


def release() -> None:
    """Release the lock if (and only if) this process owns it."""
    try:
        if LOCK_FILE.exists() and LOCK_FILE.read_text().strip() == str(os.getpid()):
            LOCK_FILE.unlink()
    except OSError:
        pass
