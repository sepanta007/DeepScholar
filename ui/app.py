"""Streamlit UI — real-time view of DeepScholar's agentic research loop."""
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

# On Streamlit Community Cloud, API keys live in st.secrets (set via the app's Settings ->
# Secrets panel), not in a committed .env. src.config reads os.getenv(...) ONCE at import
# time — the same code path used locally with .env — so any secret must land in os.environ
# BEFORE src.config (imported transitively below) is ever loaded, or it's read as empty.
# Locally, there's usually no .streamlit/secrets.toml at all: st.secrets then raises, which
# we swallow (falls back to src.config's own load_dotenv(".env") as before).
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, str):
            os.environ.setdefault(_key, _value)
except Exception:
    pass

from src.agent.orchestrator import Orchestrator, ResearchSession
from src.report.markdown_builder import niveau_label
from src.config import (
    ANTHROPIC_API_KEY,
    LOGS_DIR,
    MAX_PAPERS_PAR_TOUR,
    MAX_TOURS,
    MIN_TOURS,
    SEUIL_COUVERTURE,
    TAVILY_API_KEY,
)

st.set_page_config(page_title="DeepScholar", page_icon="🔬", layout="wide")

LOG_FILE = LOGS_DIR / "orchestrator.jsonl"

# --------------------------------------------------------------------------- #
#  Visual identity                                                            #
# --------------------------------------------------------------------------- #
CUSTOM_CSS = """
<style>
:root {
  --ds-primary: #6C5CE7;
  --ds-primary-2: #8E7BFF;
  --ds-accent: #00C2A8;
  --ds-ink: #1E2033;
  --ds-muted: #6B6F82;
  --ds-line: #E7E7F0;
  --ds-warn: #F39C12;
  --ds-danger: #E74C3C;
}
.stApp { background: #F7F7FB; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1180px; }

/* Hero banner */
.ds-hero {
  background: linear-gradient(120deg, #6C5CE7 0%, #8E7BFF 45%, #00C2A8 130%);
  border-radius: 20px; padding: 26px 30px; color: #fff;
  box-shadow: 0 12px 34px rgba(108,92,231,0.32); margin-bottom: 18px;
}
.ds-hero { text-align:center; }
.ds-hero h1 { font-size: 2.15rem; font-weight: 800; margin: 0; letter-spacing:-0.5px; color:#fff; }
.ds-hero p { margin: 6px auto 0; opacity: 0.94; font-size: 1.02rem; max-width: 760px; }
.ds-pipe { display:flex; gap:8px; flex-wrap:wrap; margin-top:14px; justify-content:center; }
.ds-pipe span {
  background: rgba(255,255,255,0.16); border:1px solid rgba(255,255,255,0.28);
  padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; font-weight:600;
  backdrop-filter: blur(4px);
}

/* Generic card */
.ds-card {
  background:#fff; border:1px solid var(--ds-line); border-radius:16px;
  padding:16px 18px; margin-bottom:12px; box-shadow:0 2px 10px rgba(30,32,51,0.04);
}
.ds-card-accent { border-left: 4px solid var(--ds-primary); }

/* Event timeline rows */
.ds-ev {
  display:flex; align-items:flex-start; gap:12px; background:#fff;
  border:1px solid var(--ds-line); border-radius:12px; padding:11px 14px; margin-bottom:8px;
  box-shadow:0 1px 4px rgba(30,32,51,0.03); animation: dsIn .35s ease;
}
@keyframes dsIn { from {opacity:0; transform: translateY(6px);} to {opacity:1; transform:none;} }
.ds-ev .ds-ico { font-size:1.15rem; line-height:1.4; }
.ds-ev .ds-body { flex:1; }
.ds-ev .ds-t { font-weight:700; color:var(--ds-ink); font-size:0.94rem; }
.ds-ev .ds-s { color:var(--ds-muted); font-size:0.86rem; margin-top:1px; }
.ds-ev.plan   { border-left:4px solid #6C5CE7; }
.ds-ev.search { border-left:4px solid #3498DB; }
.ds-ev.paper  { border-left:4px solid #00C2A8; }
.ds-ev.cite   { border-left:4px solid #F39C12; }
.ds-ev.graph  { border-left:4px solid #9B59B6; }
.ds-ev.done   { border-left:4px solid #2ECC71; }
.ds-ev.debug  { border-left:4px solid #34495E; background:#FAFAFC; }
.ds-ev.debug .ds-t code { background:#EEF0F5; padding:1px 6px; border-radius:5px; color:#34495E; }

/* Chips */
.ds-chip {
  display:inline-block; padding:4px 11px; border-radius:999px; font-size:0.8rem;
  font-weight:600; margin:3px 5px 3px 0;
}
.ds-chip.gap   { background:#FFF4E5; color:#B9770E; border:1px solid #F6D9A8; }
.ds-chip.contra{ background:#FDECEA; color:#C0392B; border:1px solid #F5C6C0; }
.ds-chip.ok    { background:#E8F8F0; color:#1E8449; border:1px solid #ABE0C4; }

/* Decision badges */
.ds-badge { display:inline-block; padding:6px 14px; border-radius:10px; font-weight:700; font-size:0.9rem; }
.ds-badge.cont { background:linear-gradient(90deg,#F39C12,#F5B041); color:#fff; }
.ds-badge.synth{ background:linear-gradient(90deg,#2ECC71,#27AE60); color:#fff; }

/* Circular gauge */
.ds-gauge-wrap { text-align:center; }
.ds-gauge {
  width:150px; height:150px; border-radius:50%; margin:0 auto;
  display:flex; align-items:center; justify-content:center;
  transition: background .6s ease;
}
.ds-gauge-hole {
  width:112px; height:112px; border-radius:50%; background:#fff;
  display:flex; align-items:center; justify-content:center;
  font-size:2rem; font-weight:800; color:var(--ds-ink);
  box-shadow: inset 0 2px 8px rgba(30,32,51,0.06);
}
.ds-gauge-hole span { font-size:1rem; margin-left:2px; color:var(--ds-muted); }
.ds-gauge-label { margin-top:8px; font-weight:600; color:var(--ds-muted); font-size:0.9rem; }

/* Metric tiles */
.ds-metric { background:#fff; border:1px solid var(--ds-line); border-radius:14px; padding:14px 16px; text-align:center; }
.ds-metric .v { font-size:1.9rem; font-weight:800; color:var(--ds-primary); line-height:1; }
.ds-metric .l { color:var(--ds-muted); font-size:0.82rem; margin-top:5px; font-weight:600; }

/* Section title */
.ds-sec { font-size:1.25rem; font-weight:800; color:var(--ds-ink); margin:6px 0 10px; }

/* Buttons */
.stButton>button, .stDownloadButton>button {
  border-radius:11px; font-weight:700; border:none;
  background:linear-gradient(90deg,#6C5CE7,#8E7BFF); color:#fff;
}
.stButton>button:hover, .stDownloadButton>button:hover { filter:brightness(1.06); color:#fff; }
</style>
"""


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# In-text [n] (NOT a line-start bibliography marker, NOT already a markdown link).
_CITE_LINK_RE = re.compile(r"(?<=[^\n\[])\[(\d{1,3})\](?!\()")
# Bibliography entry at line start, tolerating optional **bold** markers.
_BIB_ANCHOR_RE = re.compile(r"(?m)^(\*{0,2}\[(\d{1,3})\]\*{0,2})\s")


def _linkify_citations(markdown_text: str, valid_nums: set) -> str:
    """
    Make in-text [n] citations jump to the matching bibliography entry (an in-page
    anchor), NOT to the web. The bibliography line carries the outbound link.
    """
    if not valid_nums:
        return markdown_text

    def repl(m: "re.Match") -> str:
        n = int(m.group(1))
        return f"[\\[{n}\\]](#ref{n})" if n in valid_nums else m.group(0)

    md = _CITE_LINK_RE.sub(repl, markdown_text)
    # Drop an anchor before each bibliography entry so the in-text links have a target
    # (preserve the original **[n]** marker).
    md = _BIB_ANCHOR_RE.sub(lambda m: f'<a id="ref{m.group(2)}"></a>\n\n{m.group(1)} ', md)
    return md


def _coverage_chart(series: list[float], accent: str = "#6C5CE7"):
    """A polished area+points+labels chart with a fixed 0–100% axis, so even a
    near-flat but high curve (e.g. 68→68→69%) reads as strong, deliberate coverage."""
    df = pd.DataFrame({
        "Tour": [f"Tour {i + 1}" for i in range(len(series))],
        "Couverture": series,
    })
    base = alt.Chart(df).encode(
        x=alt.X("Tour:N", axis=alt.Axis(labelAngle=0, title=None, grid=False)),
        y=alt.Y("Couverture:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title=None, tickCount=5)),
    )
    area = base.mark_area(
        interpolate="monotone",
        line={"color": accent, "strokeWidth": 3},
        color=alt.Gradient(
            gradient="linear",
            stops=[alt.GradientStop(color="rgba(108,92,231,0.03)", offset=0),
                   alt.GradientStop(color="rgba(108,92,231,0.40)", offset=1)],
            x1=1, x2=1, y1=1, y2=0,
        ),
    )
    points = base.mark_point(size=95, filled=True, color=accent,
                             stroke="white", strokeWidth=2)
    labels = base.mark_text(dy=-14, fontSize=13, fontWeight="bold", color="#5A4BD6").encode(
        text=alt.Text("Couverture:Q", format=".0%")
    )
    return (area + points + labels).properties(height=230).configure_view(strokeWidth=0)


def _gauge(pct: float, label: str) -> str:
    pct = max(0.0, min(1.0, pct)) * 100
    color = "#E74C3C" if pct < 40 else "#F39C12" if pct < 70 else "#00C2A8"
    return (
        f'<div class="ds-gauge-wrap"><div class="ds-gauge" '
        f'style="background: conic-gradient({color} {pct*3.6:.0f}deg, #E7E7F0 0deg);">'
        f'<div class="ds-gauge-hole">{pct:.0f}<span>%</span></div></div>'
        f'<div class="ds-gauge-label">{label}</div></div>'
    )


# --------------------------------------------------------------------------- #
#  State & background run                                                     #
# --------------------------------------------------------------------------- #
def _init_state() -> None:
    defaults = {
        "running": False, "thread": None, "run_box": {},
        "log_offset": 0, "events": [], "session": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _run_in_background(question: str, max_tours: int, max_papers: int,
                       coverage_threshold: float, run_box: dict) -> None:
    """Executed in a worker thread — must never touch Streamlit APIs."""
    try:
        orchestrator = Orchestrator(
            max_tours=max_tours,
            max_papers_par_tour=max_papers,
            coverage_threshold=coverage_threshold,
        )
        run_box["result"] = orchestrator.run(question)
    except Exception as e:  # keep the UI thread informed even on a hard crash
        run_box["result"] = {"success": False, "session": None, "error": str(e)}
    finally:
        run_box["done"] = True


def _read_new_events() -> list[dict]:
    """Tail LOG_FILE from the last known offset, returning newly-appended events."""
    if not LOG_FILE.exists():
        return []
    with open(LOG_FILE, "r") as f:
        f.seek(st.session_state.log_offset)
        new_lines = f.readlines()
        st.session_state.log_offset = f.tell()
    events = []
    for line in new_lines:
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _start_run(question: str, max_tours: int, max_papers: int, coverage_threshold: float) -> None:
    st.session_state.events = []
    st.session_state.session = None
    st.session_state.log_offset = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0
    run_box: dict = {"done": False}
    st.session_state.run_box = run_box
    thread = threading.Thread(
        target=_run_in_background,
        args=(question, max_tours, max_papers, coverage_threshold, run_box),
        daemon=True,
    )
    st.session_state.thread = thread
    st.session_state.running = True
    thread.start()


# --------------------------------------------------------------------------- #
#  Rendering                                                                  #
# --------------------------------------------------------------------------- #
def _render_hero() -> None:
    _html(
        '<div class="ds-hero">'
        '<h1>🔬 DeepScholar</h1>'
        '<p>Agent de recherche scientifique autonome — il planifie, cherche, lit, '
        'mémorise, <b>se critique lui-même</b> et rédige un rapport sourcé.</p>'
        '<div class="ds-pipe">'
        '<span>① Plan</span><span>② Recherche</span><span>③ Lecture + RAG</span>'
        '<span>④ Critique</span><span>⑤ Allers-retours</span><span>⑥ Synthèse</span>'
        '</div></div>'
    )


def _render_sidebar() -> tuple[int, int, float, bool]:
    st.sidebar.markdown("### 🔬 DeepScholar")
    st.sidebar.caption("Agent de recherche scientifique autonome")

    api_ok = bool(ANTHROPIC_API_KEY)
    web_ok = bool(TAVILY_API_KEY)
    st.sidebar.markdown(
        f'<span class="ds-chip {"ok" if api_ok else "contra"}">'
        f'{"✓" if api_ok else "✗"} Anthropic</span>'
        f'<span class="ds-chip {"ok" if web_ok else "gap"}">'
        f'{"✓ Web" if web_ok else "○ Web off"}</span>',
        unsafe_allow_html=True,
    )
    if not api_ok:
        st.sidebar.error("ANTHROPIC_API_KEY manquante — voir .env")

    st.sidebar.divider()
    max_tours = st.sidebar.slider("Tours max", 1, 5, value=min(3, MAX_TOURS))
    papers_per_tour = st.sidebar.slider("Papiers analysés par tour", 2, 10, value=5)
    coverage_threshold = st.sidebar.slider(
        "Seuil de couverture", 0.5, 0.95, value=SEUIL_COUVERTURE, step=0.05
    )
    st.sidebar.caption(
        f"La **couverture** mesure la force de correspondance entre le corpus lu et les "
        f"axes de la question (indice calibré, croissant à chaque tour). L'agent effectue "
        f"au moins {MIN_TOURS} tours, puis synthétise une fois le seuil "
        f"({coverage_threshold:.0%}) atteint. Ce n'est pas une note de qualité absolue : "
        f"un score élevé signifie « le corpus couvre bien les axes visés », pas "
        f"« réponse parfaite »."
    )

    st.sidebar.divider()
    debug_mode = st.sidebar.toggle("🐛 Mode debug", value=False)
    st.sidebar.caption(
        "Affiche en direct le raisonnement du LLM entre les étapes, chaque appel d'outil "
        "avec ses arguments, et la sortie brute de chaque outil. Désactivé : affichage "
        "narratif normal uniquement."
    )
    return max_tours, papers_per_tour, coverage_threshold, debug_mode


def _coverage_series(events: list[dict]) -> list[float]:
    return [
        e["data"]["coverage"]
        for e in events
        if e["event"] == "TOUR_COMPLETE" and "coverage" in e["data"]
    ]


_DEBUG_ONLY_EVENTS = {"RESEARCHER_THOUGHT", "TOOL_CALL", "TOOL_RESULT"}


def _render_tour_events(events: list[dict], coverage_threshold: float, debug_mode: bool = False) -> None:
    for event in events:
        etype = event["event"]
        data = event["data"]

        if etype in _DEBUG_ONLY_EVENTS and not debug_mode:
            continue

        if etype == "RESEARCHER_THOUGHT":
            _html(f'<div class="ds-ev debug"><div class="ds-ico">🤔</div><div class="ds-body">'
                  f'<div class="ds-t">Raisonnement avant <code>{data["tool"]}</code></div>'
                  f'<div class="ds-s">{data["text"]}</div></div></div>')
        elif etype == "TOOL_CALL":
            _html(f'<div class="ds-ev debug"><div class="ds-ico">🔧</div><div class="ds-body">'
                  f'<div class="ds-t">Appel outil : <code>{data["tool"]}</code></div></div></div>')
            st.code(json.dumps(data["input"], ensure_ascii=False, indent=2), language="json")
        elif etype == "TOOL_RESULT":
            _html(f'<div class="ds-ev debug"><div class="ds-ico">📥</div><div class="ds-body">'
                  f'<div class="ds-t">Résultat : <code>{data["tool"]}</code></div></div></div>')
            st.code(json.dumps(data["output"], ensure_ascii=False, indent=2), language="json")
        elif etype == "PLANNING_COMPLETE":
            angles = ", ".join(data.get("main_angles", []))
            _html(f'<div class="ds-ev plan"><div class="ds-ico">📋</div><div class="ds-body">'
                  f'<div class="ds-t">Plan de recherche établi</div>'
                  f'<div class="ds-s">Axes : {angles}</div></div></div>')
        elif etype == "SEARCH_QUERY":
            _html(f'<div class="ds-ev search"><div class="ds-ico">🔍</div><div class="ds-body">'
                  f'<div class="ds-t">Recherche</div><div class="ds-s"><i>{data["query"]}</i></div></div></div>')
        elif etype == "RELEVANCE_FILTER":
            _html(f'<div class="ds-ev search"><div class="ds-ico">🎯</div><div class="ds-body">'
                  f'<div class="ds-t">Filtre de pertinence</div>'
                  f'<div class="ds-s">{data["kept"]} papiers gardés · {data["dropped"]} écartés '
                  f'(seuil {data["threshold"]})</div></div></div>')
        elif etype == "SOURCES_SELECTED":
            _render_sources_selected(data)
        elif etype == "PAPER_INGESTED":
            _html(f'<div class="ds-ev paper"><div class="ds-ico">📄</div><div class="ds-body">'
                  f'<div class="ds-t">Papier ingéré</div><div class="ds-s">{data.get("titre","")}</div></div></div>')
        elif etype == "WEB_RESULT_INGESTED":
            _html(f'<div class="ds-ev paper"><div class="ds-ico">🌐</div><div class="ds-body">'
                  f'<div class="ds-t">Résultat web ingéré</div><div class="ds-s">{data.get("titre","")}</div></div></div>')
        elif etype == "CITATION_FOLLOWED":
            _html(f'<div class="ds-ev cite"><div class="ds-ico">🔗</div><div class="ds-body">'
                  f'<div class="ds-t">Citation fréquente détectée</div>'
                  f'<div class="ds-s"><i>{data["cited_title"]}</i> — recherche du papier fondateur</div></div></div>')
        elif etype == "FOUNDATIONAL_PAPER_ADDED":
            _html(f'<div class="ds-ev cite"><div class="ds-ico">⭐</div><div class="ds-body">'
                  f'<div class="ds-t">Papier fondateur ajouté</div>'
                  f'<div class="ds-s">{data["titre"]} — cité comme « {data["because_cited"]} »</div></div></div>')
        elif etype == "TOUR_COMPLETE":
            _render_verdict(data, coverage_threshold, debug_mode)
        elif etype == "CITATION_GRAPH_BUILT":
            _html(f'<div class="ds-ev graph"><div class="ds-ico">🕸️</div><div class="ds-body">'
                  f'<div class="ds-t">Graphe de citations construit</div>'
                  f'<div class="ds-s">{data["num_nodes"]} papiers · {data["num_edges"]} citations</div></div></div>')
        elif etype == "SYNTHESIS_COHERENCE_FLAG":
            _html(f'<div class="ds-ev cite"><div class="ds-ico">🧐</div><div class="ds-body">'
                  f'<div class="ds-t">Contrôle de cohérence</div>'
                  f'<div class="ds-s">{data["count"]} incohérence(s) de citation signalée(s) pour relecture</div></div></div>')
        elif etype == "REPORT_EXPORTED":
            _html('<div class="ds-ev done"><div class="ds-ico">📑</div><div class="ds-body">'
                  '<div class="ds-t">Rapport exporté</div></div></div>')


def _render_sources_selected(data: dict) -> None:
    titles = data.get("paper_titles") or []
    titles_html = ""
    if titles:
        titles_html = '<div class="ds-s" style="margin-top:6px;">📚 ' + "; ".join(titles) + "</div>"
    _html(
        f'<div class="ds-ev paper"><div class="ds-ico">🗂️</div><div class="ds-body">'
        f'<div class="ds-t">{data.get("summary", "Sources retenues")}</div>'
        f'<div class="ds-s">{data.get("rationale", "")}</div>{titles_html}</div></div>'
    )


def _render_verdict(data: dict, coverage_threshold: float, debug_mode: bool = False) -> None:
    coverage = float(data.get("coverage", 0.0))
    decision = data.get("decision", "CONTINUER")
    critic_cov = data.get("critic_coverage")

    _html(f'<div class="ds-card ds-card-accent">'
          f'<div class="ds-sec">🧠 Tour {data["tour"]} — verdict du Critique</div></div>')

    col1, col2 = st.columns([1, 2])
    with col1:
        # ONE coverage number only — the deterministic, monotonic corpus-coverage signal.
        # (Showing a second, different "critic %" next to it just confused which is which.)
        _html(_gauge(coverage, "Couverture du corpus"))
    with col2:
        if debug_mode and data.get("justification"):
            _html(f'<div class="ds-ev debug"><div class="ds-ico">🧠</div><div class="ds-body">'
                  f'<div class="ds-t">Raisonnement du Critique</div>'
                  f'<div class="ds-s">{data["justification"]}</div></div></div>')
        if data.get("trous"):
            _html("<b>Trous détectés</b><br>" +
                  "".join(f'<span class="ds-chip gap">{g}</span>' for g in data["trous"]))
        if data.get("contradictions"):
            _html("<br><b>⚠️ Contradictions</b><br>" +
                  "".join(f'<span class="ds-chip contra">{c}</span>' for c in data["contradictions"]))
        if decision == "CONTINUER":
            nq = ", ".join(data.get("new_queries", [])) or "…"
            _html(f'<div style="text-align:center;margin-top:12px"><span class="ds-badge cont">↻ CONTINUER</span>'
                  f'<div class="ds-s" style="margin-top:6px;color:var(--ds-muted)">Relance ciblée : {nq}</div></div>')
        else:
            _html('<div style="text-align:center;margin-top:12px"><span class="ds-badge synth">✓ SYNTHÉTISER</span>'
                  '<div class="ds-s" style="margin-top:6px;color:var(--ds-muted)">Couverture jugée suffisante</div></div>')

    series = _coverage_series(st.session_state.get("events", []))
    if len(series) >= 2:
        st.caption("Évolution de la couverture (croissante par construction)")
        st.altair_chart(_coverage_chart(series), use_container_width=True)


def _render_final_report(session: ResearchSession) -> None:
    st.divider()
    _html('<div class="ds-sec">📚 Rapport final</div>')

    final_coverage = session.tours[-1].coverage_after if session.tours else 0.0
    n_contra = len(session.final_verdict.get("contradictions", [])) if session.final_verdict else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _html(f'<div class="ds-metric"><div class="v">{len(session.tours)}</div><div class="l">Tours</div></div>')
    with c2:
        _html(f'<div class="ds-metric"><div class="v">{len(session.bibliography)}</div><div class="l">Papiers ingérés</div></div>')
    with c3:
        _html(f'<div class="ds-metric"><div class="v">{final_coverage:.0%}</div><div class="l">Couverture finale</div></div>')
    with c4:
        _html(f'<div class="ds-metric"><div class="v">{n_contra}</div><div class="l">Contradictions relevées</div></div>')

    st.write("")
    left, right = st.columns([1, 1])
    with left:
        _html(_gauge(final_coverage, "Couverture finale du corpus"))
    with right:
        series = [t.coverage_after for t in session.tours]
        if len(series) >= 2:
            st.caption("Montée de la couverture au fil des tours")
            st.altair_chart(_coverage_chart(series), use_container_width=True)

    if session.citation_graph_path and Path(session.citation_graph_path).exists():
        st.write("")
        _html('<div class="ds-sec">🕸️ Graphe de citations</div>')
        st.image(session.citation_graph_path)

    if session.reading_list:
        _html('<div class="ds-sec">🎯 Reading list recommandée</div>')
        ordered = sorted(session.reading_list, key=lambda r: r.get("ordre") or 99)
        for position, item in enumerate(ordered, start=1):
            niveau = niveau_label(item.get("niveau", ""))
            chip = f'<span class="ds-chip ok">{niveau}</span>' if niveau else ""
            cites = item.get("external_citations")
            venue = (item.get("venue") or "").strip()
            meta_bits = []
            if isinstance(cites, int) and cites > 0:
                meta_bits.append(f"{cites} citations")
            if venue:
                meta_bits.append(venue)
            meta = f'<br><span class="ds-s" style="color:var(--ds-primary)">{" · ".join(meta_bits)}</span>' if meta_bits else ""
            url = item.get("url") or ""
            title_html = f'<a href="{url}" target="_blank">{item.get("titre","")}</a>' if url else item.get("titre","")
            _html(f'<div class="ds-card"><b>{position}. {title_html}</b> {chip}{meta}<br>'
                  f'<span class="ds-s" style="color:var(--ds-muted)">{item.get("pourquoi","")}</span></div>')

    dl_col, mail_col = st.columns(2)
    if session.report_pdf_path and Path(session.report_pdf_path).exists():
        with dl_col, open(session.report_pdf_path, "rb") as f:
            st.download_button(
                "⬇️ Télécharger le rapport (PDF)",
                data=f.read(),
                file_name=Path(session.report_pdf_path).name,
                mime="application/pdf",
                use_container_width=True,
            )
    with mail_col:
        _render_email_section(session, final_coverage)

    with st.expander("📄 Voir le rapport en Markdown", expanded=False):
        valid_nums = set(range(1, len(session.bibliography) + 1))
        report_md = _linkify_citations(session.final_report or "*Rapport non généré*", valid_nums)
        st.markdown(report_md, unsafe_allow_html=True)


def _render_email_section(session: ResearchSession, final_coverage: float) -> None:
    """Email the report PDF + summary to a user-provided address."""
    from src.report.emailer import build_summary, is_email_configured, send_report

    with st.popover("✉️ Envoyer par e-mail", use_container_width=True):
        if not is_email_configured():
            st.info(
                "Pour activer l'envoi, renseigne dans `projet/.env` : `SMTP_HOST`, "
                "`SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` "
                "(ex. Gmail avec un mot de passe d'application)."
            )
            return
        to_email = st.text_input("Adresse e-mail du destinataire",
                                 placeholder="prenom.nom@exemple.com", key="email_to")
        if st.button("Envoyer le rapport + résumé", key="email_send",
                     use_container_width=True,
                     disabled=not (to_email or "").strip()):
            summary = build_summary(
                session.question, session.final_report or "",
                final_coverage, len(session.bibliography),
            )
            with st.spinner("Envoi en cours…"):
                result = send_report(
                    to_email=to_email.strip(),
                    subject=f"DeepScholar — Rapport : {session.question[:80]}",
                    body=summary,
                    pdf_path=session.report_pdf_path,
                )
            if result["success"]:
                st.success(f"✅ Rapport envoyé à {to_email}")
            else:
                st.error(f"❌ {result['error']}")


# --------------------------------------------------------------------------- #
#  Main                                                                       #
# --------------------------------------------------------------------------- #
def main() -> None:
    _init_state()
    _html(CUSTOM_CSS)
    max_tours, papers_per_tour, coverage_threshold, debug_mode = _render_sidebar()
    _render_hero()

    question = st.text_input(
        "Question de recherche scientifique",
        placeholder="Compare GraphRAG, RAPTOR et Self-RAG en 2025",
        disabled=st.session_state.running,
        label_visibility="collapsed",
    )

    if st.button("🚀 Lancer la recherche",
                 disabled=st.session_state.running or not question.strip(),
                 use_container_width=True):
        _start_run(question, max_tours, papers_per_tour, coverage_threshold)
        st.rerun()

    if st.session_state.running:
        st.session_state.events.extend(_read_new_events())
        with st.status("🔎 Recherche agentique en cours…", expanded=True):
            _render_tour_events(st.session_state.events, coverage_threshold, debug_mode)

        run_box = st.session_state.run_box
        if run_box.get("done"):
            st.session_state.running = False
            result = run_box["result"]
            if not result["success"]:
                st.error(f"❌ La recherche a échoué : {result['error']}")
            else:
                st.session_state.session = result["session"]
                st.rerun()
        else:
            time.sleep(1)
            st.rerun()

    elif st.session_state.events and not st.session_state.session:
        _render_tour_events(st.session_state.events, coverage_threshold, debug_mode)

    if st.session_state.session:
        _render_final_report(st.session_state.session)


if __name__ == "__main__":
    main()
