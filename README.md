# 🔬 DeepScholar

**🌐 Live demo:** [deep-scholar.streamlit.app](https://deep-scholar.streamlit.app)

**Autonomous scientific research agent.** Ask a question in natural language
("Compare GraphRAG, RAPTOR and Self-RAG in 2025") and DeepScholar plans a strategy,
**decides for itself — through real tool calls — what to search and when**, reads the PDFs,
stores everything in a vector database, **self-evaluates**, **re-launches targeted searches**
on its own gaps, detects contradictions, follows citation chains, then produces a
**sourced comparative report** (Markdown + PDF).

The heart of the project is not a linear "search → answer" pipeline, but a **genuine iterative agentic loop**:

```
Plan → Act (native tool-calling) → Observe → Critique → (Replan if coverage is insufficient) → Synthesis
```

The **Act** phase is not a fixed Python sequence: on each tour the LLM is given a menu of
real tools (`search_arxiv`, `search_web`, `follow_citation`, `finish_tour`) via Claude's
native tool-calling API, and decides itself which one to call, with which arguments,
reacting to the result of each call before choosing the next.

---

## 🏗️ Architecture

```
                         ┌────────────────────────────────────────────┐
                         │                ORCHESTRATOR                 │
                         │   loop Plan → (Act → Observe → Critique)*    │
                         └────────────────────────────────────────────┘
                            │              │               │        ▲
                    ┌───────┘        ┌─────┘         ┌──────┘        │ verdict
                    ▼                ▼               ▼               │ (coverage,
              ┌─────────┐   ┌──────────────────┐  ┌───────────┐ ┌─────────┐  gaps,
              │ PLANNER │   │    RESEARCHER     │  │    RAG    │ │ CRITIC  │  contradictions,
              │decompose│   │  (Act — Claude    │  │ (ChromaDB)│ │ self-   │  new
              │ the Q   │   │  native tool-use) │  └───────────┘ │evaluates│  queries)
              │ into    │   └──────────────────┘        ▲        └─────────┘
              │ sub-Qs  │         │   chooses:           │              │
              └─────────┘         │  search_arxiv        │              ▼
                                  │  search_web          │        decision:
                                  │  follow_citation ─────┘     CONTINUE ──┐
                                  │  finish_tour                   or      │ (feedback loop)
                                  ▼                            SYNTHESIZE  │
                    ┌─────────────────────────────┐                       │
                    │ download_pdf / read_pdf     │                       ▼
                    │ extract_metadata            │               ┌────────────────┐
                    │ rag_ingest / rag_query       │               │   SYNTHESIS    │
                    │ extract_references           │               │ table + graph  │
                    │ citation_graph               │               │ + reading list │
                    │ compare_methods              │               │ + PDF report   │
                    │ recommend_papers / export     │               └────────────────┘
                    └─────────────────────────────┘                       │
                                                                           ▼
                                                                  ┌────────────────┐
                                                                  │  Streamlit UI   │
                                                                  │ (real-time +    │
                                                                  │  debug mode 🐛) │
                                                                  └────────────────┘
```

**Integration contract:** every MCP tool always returns `{"success": bool, "data": {...}, "error": str | None}`.
The tools exposed to the Researcher (`search_arxiv`, `search_web`, `follow_citation`) are thin
wrappers around these same MCP tools — the LLM chooses the action, Python executes it and
enforces the budgets.

---

## ⚡ Installation (3 commands)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in your keys in .env
```

Set at least `ANTHROPIC_API_KEY` in `.env`. `TAVILY_API_KEY` is optional
(without it, web search is disabled but ArXiv still works).

> Embeddings run **locally** (`sentence-transformers`, ~22 MB downloaded on first launch):
> **no API cost** for the vector memory.

---

## 🚀 Usage

```bash
# Real-time demo UI (recommended) — clean launcher: refuses to start if
# another agent is already running, and starts from a fresh log.
./scripts/start_ui.sh
#   (equivalent to: streamlit run ui/app.py)

# Agent from the CLI on a question
python -m src.agent.orchestrator --question "Compare GraphRAG and RAPTOR in 2025"

# Pre-configured, timed demo run (reduced budget: 2-3 tours)
python scripts/run_demo.py --preset 1

# Reset the local state between runs (memory + logs; --all for everything)
python scripts/reset.py

# MCP server alone (to debug the tools independently of the agent)
python -m src.mcp_server.server
```

> ⚠️ **One agent at a time.** `run_demo.py` and the UI are two **independent** ways to
> launch the agent — this is NOT a server/client pair. Running them at the same time would
> make them fight over the same ChromaDB (SQLite) database and the same log. A **lock**
> (`src/agent/runlock.py`) now blocks the second one with a clear message; `start_ui.sh`
> also refuses to start twice.

Generated reports (Markdown + PDF + citation graph) land in `data/reports/`.

### ☁️ Deployment (Streamlit Community Cloud)

This repository has DeepScholar at its root, so no special layout is needed: point the app
to `ui/app.py`, and Streamlit Cloud finds `requirements.txt` and `.streamlit/config.toml` at
the repo root. Set the API keys (`ANTHROPIC_API_KEY`, etc.) in the app's **Settings → Secrets**
panel — `ui/app.py` copies any `st.secrets` into `os.environ` before `src.config` is imported,
so the exact same code path works both locally (via `.env`) and on the Cloud (via Secrets).

### 🐛 Debug mode (UI)

A **"Debug mode"** toggle in the UI sidebar (off by default — when off it does not change the
normal narrative display at all). When on, the live timeline additionally shows, in their
exact chronological place:

- **the LLM's reasoning** before each tool call (the Researcher's free text, and the Critic's
  justification);
- **each tool call with its exact arguments** (`search_arxiv(query=...)`, etc.);
- **the raw output of each tool** (papers found/ingested, remaining budget, errors).

This is the instrument meant to showcase the *reason → act → observe* loop during the demo.

---

## 🧠 The Act phase: the Researcher (native tool-calling)

On each tour, `src/agent/orchestrator.py` builds a **situation report** (`_build_tour_context`)
— the plan angles on tour 1, or the Critic's verdict (gaps, contradictions, leads) and the
citation candidates from tour 2 on — then hands it to `src/agent/researcher.py`, which runs a
**real Claude tool-calling loop**:

| Tool | Role | Who decides to call it |
|------|------|------------------------|
| `search_arxiv(query)` | Searches ArXiv, filters by relevance, downloads/reads/ingests | The LLM (query + decision to run it) |
| `search_web(query)` | Searches the web via Tavily, ingests the relevant snippets | The LLM |
| `follow_citation(title)` | Fetches a specific paper, cited ≥`CITATION_MIN_COUNT` times but absent from the corpus | The LLM (among the candidates provided in the context) |
| `finish_tour(reason)` | Ends this research tour | The LLM |

The LLM observes the real result of each call (number of papers found/ingested, remaining
budget) before deciding the next action — never a fixed Python sequence like
"run these 3 queries in this order".

**Anti-monopolization guard:** a broad query can legitimately match many relevant papers. To
keep it from grabbing the whole tour's paper budget by itself (and starving the other
sub-questions), a single `search_arxiv` call can never ingest more than **half of the tour's
remaining paper budget** (`math.ceil(remaining/2)`). The tool then returns an explicit message
("N papers left, search another angle") — it's the LLM that decides to redirect its next
search, Python only prevents one call from consuming everything.

---

## 🧰 MCP tools (implementation)

The tools below carry the `{success, data, error}` contract and are registered on a FastMCP
server (`src/mcp_server/server.py`, runnable on its own for debugging). The Researcher calls
them directly in Python (not via the MCP protocol at runtime); `search_arxiv` / `search_web` /
`follow_citation` are thin wrappers that add budget management and RAG ingestion.

| Tool | Role |
|------|------|
| `arxiv_search(query, max_results, date_min)` | ArXiv search → JSON `{title, authors, abstract, date, pdf_url, arxiv_id}` |
| `web_search(query)` | Web search via Tavily → `{title, url, snippet}` |
| `watch_topic(topic, days)` | Watch mode: new ArXiv papers from the last N days *(implemented, not yet wired into the main loop)* |
| `download_pdf(url)` | Download (normalizes ArXiv abs/pdf links, handles caching) |
| `read_pdf(path)` | Page-by-page text **+ table** extraction (header/footer cleanup) |
| `extract_metadata(path)` | Title, authors, year + isolation of the *References* section |
| `rag_ingest(doc_id, text, ...)` | Chunking + embeddings + ChromaDB storage (deduplicated) |
| `rag_query(question, k)` | Semantic search → sourced passages `{text, paper, page, score}` |
| `compare_methods(methods, criteria)` | Targeted excerpts (paper × criterion) for the comparison table |
| `extract_references(text)` | Parses the bibliography into individual entries |
| `citation_graph(refs_by_doc, ...)` | Citation graph (networkx, fuzzy matching) → PNG + most-cited papers |
| `recommend_papers(question, candidates)` | Prioritized, justified reading list |
| `export_report(markdown)` | Markdown → PDF (**ReportLab**, zero system dependencies) |

Source credibility (Semantic Scholar + OpenAlex, `tools_credibility.py`): citation counts and
publication venue, used **only for ranking**, never to exclude a niche or recent paper.

---

## 📁 Project structure

```
src/
  config.py                 # global constants (thresholds, budgets, paths, keys)
  mcp_server/                # FastMCP server + tools (search, PDF, RAG, citations, credibility, export)
  rag/                       # chunking, local embeddings, ChromaDB vector store
  agent/
    orchestrator.py           # Plan -> Act -> Observe -> Critique -> Synthesis loop
    planner.py                 # question decomposition (retry on failure)
    researcher.py               # Act: Claude native tool-calling loop
    critic.py                    # coverage evaluation, CONTINUE/SYNTHESIZE decision
    synthesizer.py                # final synthesis writing (LLM, in French)
    prompts.py                     # all system prompts, centralized
  pdf_pipeline/              # PDF download + extraction (PyMuPDF)
  report/                    # Markdown building, PDF export (ReportLab), email delivery
ui/app.py                   # real-time Streamlit interface (+ debug mode 🐛)
scripts/                    # run_demo.py, reset.py, demo_integration.py
data/                       # papers/, chroma_db/, reports/, logs/ (gitignored)
```

> Note: the LLM prompts (`prompts.py`) and the Streamlit UI text are intentionally kept in
> **French** — DeepScholar generates its reports and drives its interface in French by design.
> All code, comments, docstrings and this documentation are in English.

---

## ⚙️ Configuration (`.env`)

| Variable | Default | Role |
|----------|---------|------|
| `ANTHROPIC_API_KEY` | — | **Required** — all LLM calls (Haiku 4.5 only) |
| `TAVILY_API_KEY` | — | Optional — web search |
| `MAX_TOURS` | `5` | Maximum tour budget for the loop (2-3 for the demo) |
| `MIN_TOURS` | `3` | Floor of tours before an early synthesis is accepted |
| `MAX_PAPERS_PAR_TOUR` | `5` | Budget of papers ingested per tour |
| `MAX_TOOL_CALLS_PER_TOUR` | `5` | Max number of tool calls (search_arxiv/web/follow_citation) per tour |
| `SEUIL_COUVERTURE` | `0.8` | Coverage ≥ threshold → move to synthesis |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `512` / `50` | RAG chunking |
| `ENABLE_RELEVANCE_FILTER` | `1` | Score relevance (local embeddings) before downloading |
| `RELEVANCE_THRESHOLD` | `0.15` | Minimum abstract↔question similarity to keep a paper |
| `ENABLE_WEB_SEARCH` | `1` | Offer the `search_web` tool to the Researcher (if `TAVILY_API_KEY`) |
| `ENABLE_CITATION_FOLLOWING` | `1` | Offer the `follow_citation` tool to the Researcher |
| `CITATION_MIN_COUNT` | `2` | Number of sources citing a paper to make it a "follow candidate" |
| `MAX_CITATION_FOLLOWS_PAR_TOUR` | `2` | Budget of citation-followed papers per tour |
| `SMTP_HOST` / `SMTP_USER` / ... | — | Optional — enables the report's "✉️ Send by email" button |

The number of tours, the re-search queries, **and the choice of tools called on each tour** are
decided by the LLM (Critic then Researcher), never hardcoded — that is what makes the loop
truly agentic. The variables above are **budgets/guardrails** enforced in Python, not decisions
made in its place.

### 🔁 The three feedback loops

1. **Coverage gaps** — the Critic lists the gaps → passed to the next tour's Researcher, which
   decides on the `search_arxiv`/`search_web` queries to fill them.
2. **Contradictions** — divergences between papers detected and displayed → arbitrated the same
   way on the next tour.
3. **Citation following** — a paper cited by ≥ `CITATION_MIN_COUNT` already-read sources but
   absent from the corpus is proposed as a candidate; it's the Researcher that decides to call
   `follow_citation` on that title ("RAPTOR is cited 3× → I read it").

---

## 🎯 Mapping to the hackathon tasks

| Task | Where |
|------|-------|
| 1. Repo setup | this `README`, `.env.example`, `requirements.txt`, `.gitignore` |
| 2. MCP server + search | `src/mcp_server/server.py`, `tools_search.py` |
| 3. PDF pipeline | `src/pdf_pipeline/`, `tools_pdf.py` |
| 4. RAG memory | `src/rag/`, `tools_rag.py` |
| 5. Orchestrator + agentic loop | `src/agent/orchestrator.py`, `planner.py`, `researcher.py` |
| 6. Native tool-calling (Act) | `src/agent/researcher.py` — the LLM chooses the tool, the arguments, and when to stop |
| 7. Critic module | `src/agent/critic.py` |
| 8. Citation following | `tools_citations.py`, `researcher.py::follow_citation` |
| 9. Recommendation + watch mode | `tools_export.recommend_papers`, `tools_search.watch_topic` |
| 10. Synthesis & export | `src/report/`, `tools_export.export_report` |
| 11. Real-time UI + debug mode | `ui/app.py` |
| 12. Demo & pitch | `scripts/run_demo.py` (timed presets) |

---

## 📄 License

This project is licensed under the [MIT License](https://github.com/sepanta007/DeepScholar/blob/master/LICENSE).
