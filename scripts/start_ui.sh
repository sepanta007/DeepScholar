#!/usr/bin/env bash
# Clean launcher for the DeepScholar Streamlit UI.
#
# Prevents the classic mistake of running run_demo.py AND the UI at the same
# time (they would fight over the same ChromaDB + event log). Activates the
# venv and starts the display log fresh so the UI never replays an old run.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Refuse to start if another DeepScholar agent is already running.
if pgrep -f "run_demo.py" >/dev/null || pgrep -f "streamlit run ui/app.py" >/dev/null; then
  echo "⚠️  A DeepScholar agent is already running (run_demo.py or another UI)."
  echo "    Close it first (Ctrl+C in its terminal). Never run both at the same time."
  exit 1
fi

# 2. Activate the virtualenv. `venv/` (see the README setup command) is the
# canonical, working environment for this project — prefer it over `.venv/`,
# which has been left behind broken (its pip shebang points at a python that
# no longer exists) on at least one dev machine.
if [[ -f venv/bin/activate ]]; then
  source venv/bin/activate
elif [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
elif [[ -f ../.venv/bin/activate ]]; then
  source ../.venv/bin/activate
else
  echo "⚠️  No venv found. Create it with: python -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

# 3. Fresh event log so the live view starts clean.
mkdir -p data/logs
: > data/logs/orchestrator.jsonl

echo "🔬 DeepScholar UI → http://localhost:8501"
exec streamlit run ui/app.py
