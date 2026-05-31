# Local Multi-Agent SLM Development System

A fully **offline**, **multi-agent** software development pipeline that takes a natural-language
project goal and produces a runnable codebase — source files, database migrations, tests, and
docs — using small language models (≤ 9 B parameters) run locally through Ollama.

Agents communicate through human-readable `.context/*.md` files on disk, so the entire pipeline is
inspectable and editable mid-run. See [`project.md`](./project.md) for the full architecture
specification (the source of truth).

---

## Quick start

### 1. Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | Uses `list[str]`, `TypedDict`, etc. |
| Ollama | `curl -fsSL https://ollama.ai/install.sh \| sh` |
| 8 GB RAM | Minimum; 16 GB recommended |
| Optional GPU | NVIDIA (CUDA 11.8+) or Apple Silicon for ~5× speedup |

### 2. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Pull the models

```bash
ollama pull qwen2.5:7b              # orchestrator
ollama pull qwen2.5-coder:7b        # code, debug, db, test, docs
ollama pull qwen2.5-coder:3b        # exec (fast, simple task)
```

Total download: ~11.5 GB. Verify with `ollama list`.

### 4. Start Ollama

```bash
ollama serve                        # listens on localhost:11434
```

### 5. Run the pipeline

```bash
python run.py \
  --goal "Build a FastAPI REST API for a personal book collection with SQLite" \
  --workspace ./my_books_api \
  --stack "Python, FastAPI, SQLAlchemy, pytest"
```

Add `--constraints "..."` for any extra rules (Postgres connection string, no async,
specific libraries, etc.).

---

## What you get

After a run the workspace looks like this:

```
my_books_api/
├── .context/                ← agent memory (markdown — inspect anytime)
│   ├── PROJECT.md           ← goal + stack + constraints
│   ├── STATUS.md            ← current phase + task progress (overwritten)
│   ├── DECISIONS.md         ← append-only architecture log
│   ├── ERRORS.md            ← append-only error history + resolutions
│   ├── agents/              ← per-agent working memory
│   ├── snapshots/           ← rolling STATUS.md history (20 kept)
│   └── RUN_SUMMARY.json     ← machine-readable run summary
├── src/                     ← application source
├── tests/                   ← pytest test suite
├── db/migrations/           ← SQL migration files (when DB used)
├── requirements.txt
└── README.md                ← project readme written by Docs agent
```

---

## Web UI (Streamlit)

A browser-based frontend is included in `app.py`.

```bash
streamlit run app.py
```

Open the printed URL (default `http://localhost:8501`). The UI provides:

- **Sidebar form** — goal, workspace, stack, constraints, and all advanced CLI flags
- **▶ Run / ■ Stop** buttons — starts/stops the pipeline subprocess
- **📋 Live log tab** — streams the agent-by-agent output log in real time (auto-refreshes every 2 s)
- **📊 Status tab** — renders the workspace's `STATUS.md` live
- **🔴 Errors tab** — renders the `ERRORS.md` log
- **📁 Files tab** — browse and view every generated file with syntax highlighting

> Ollama must be running (`ollama serve`) before clicking **▶ Run**.

---

## Watching a run

In a second terminal:

```bash
watch -n 2 cat my_books_api/.context/STATUS.md
tail -f my_books_api/.context/ERRORS.md
```

If the pipeline gets stuck, you can edit `.context/agents/debug.md` (or the failing source file)
and the next agent step will pick up your changes.

---

## CLI reference

| Flag | Default | Effect |
|---|---|---|
| `--goal` | _required_ | Plain-English project description |
| `--workspace` | _required_ | Output directory (created if missing) |
| `--stack` | `""` | Tech stack hint (e.g. `"Python, FastAPI"`) |
| `--constraints` | `""` | Free-text constraints |
| `--resume` | off | Resume a previous run — reloads `PLAN.json`, skips already-completed tasks |
| `--ollama` | `http://localhost:11434` | Ollama API base URL |
| `--max-retries` | `3` | Debug retries per failing task |
| `--error-budget` | `12` | Total errors before pipeline aborts |
| `--recursion-limit` | `200` | LangGraph internal step cap |

---

## Agents

The pipeline has seven specialist agents. Five are planned by the Orchestrator; two (Exec and Debug) are invoked automatically by the pipeline router.

### Orchestrator — `qwen2.5:7b`

Decomposes the user's goal into an ordered, dependency-aware list of subtasks. Each subtask is assigned to exactly one of the five specialist agents. The Orchestrator runs once at the start of the pipeline and writes the plan to `PLAN.json`. It does not write any source code.

**Output:** JSON plan with `subtasks[]`, each containing `id`, `agent`, `description`, `depends_on`, and `files_involved`.

---

### Code — `qwen2.5-coder:7b`

Writes and refactors application source files. Given a task description and a list of files to produce, it generates complete file contents. Can create new files or overwrite existing ones. Also handles inline docstrings and comments (not the Docs agent).

**Output:** JSON with a `files[]` array — each entry has `path` and `content`.

---

### DB — `qwen2.5-coder:7b`

Designs database schemas and writes SQL migration files plus SQLAlchemy ORM models. Only invoked when the goal explicitly requires a database or persistent storage. Uses SQLite + SQLAlchemy 2.x (`DeclarativeBase` / `Mapped[...]`) by default. Migrations are additive — never drops existing tables unless instructed.

**Output:** JSON with `schema_description`, `files[]` (SQL migrations + ORM models), and `notes` (indexes, constraints, warnings).

---

### Test — `qwen2.5-coder:7b`

Writes `pytest` test suites for existing source files. Auto-discovers source files when `files_involved` is ambiguous and injects `from module import *` when the model forgets import statements. Rejects placeholder content (bare `...` or `pass`). Uses `unittest.mock` — never `pytest.mock`.

**Output:** JSON with `test_files[]` (path + content) and `coverage_notes`.

---

### Docs — `qwen2.5-coder:7b`

Writes markdown documentation: README.md, docs/*.md. Restricted to markdown output only — docstrings and inline comments are handled by the Code agent. Supports `create`, `overwrite`, and surgical `patch` actions per file.

**Output:** JSON with `files[]` (path, action, content / old_str + new_str) and `notes`.

---

### Exec — `qwen2.5-coder:3b` *(auto-invoked)*

Runs after every Code / DB / Test / Docs step to verify the output. Asks the LLM for the single most appropriate shell command (e.g. `python -m pytest -q`, `python src/main.py`, or `ls` for non-executable files), then executes it in the workspace. Never runs `py_compile` on non-Python files. Reports pass/fail back to the router.

**Output:** JSON with `command` and `reason`; the pipeline captures stdout/stderr and exit code.

---

### Debug — `qwen2.5-coder:7b` *(auto-invoked on exec failure)*

Receives the stderr output, the failing command, and the relevant source files. Produces the minimum surgical patches needed to fix the issue. Prefers `old_str` / `new_str` patch pairs; falls back to a full-file rewrite when the patch can't be matched. After `--max-retries` failed attempts the task is marked failed and the pipeline moves on.

**Output:** JSON with `root_cause`, `fix_description`, `patches[]` (path, old_str, new_str), `confidence`, and `retry_suggested`.

---

## Architecture (one-screen view)

```
       User goal
          │
          ▼
   ┌──────────────┐
   │ Orchestrator │   qwen2.5:7b — decomposes into subtasks
   └──────┬───────┘
          │
   ┌──────▼──────────────────────────────────────┐
   │      route_task (next runnable subtask)     │
   └────┬─────┬─────┬─────┬───────────┬──────────┘
        │     │     │     │           │
      code   db   test  docs        exec ◄──── debug
        │     │     │     │           │         ▲
        └─────┴─────┴─────┴──► exec ──┤         │
                                      ├──── (fail) ┘
                                      └──── (ok) → route
```

Every code/db/test/docs step is followed by an `exec` verification step. On failure, the Debug
agent applies a surgical patch and `exec` retries. After `--max-retries` failures the task is
skipped (its dependents still proceed). After `--error-budget` total exhausted retries the
pipeline aborts cleanly.

---

## Project layout

```
multi_agent_sys/
├── run.py                       # CLI entry + LangGraph pipeline
├── app.py                       # Streamlit web UI
├── requirements.txt
├── project.md                   # full architecture spec (source of truth)
├── README.md                    # this file
├── core/
│   ├── __init__.py
│   ├── base_agent.py            # BaseAgent — LLM calls + context injection
│   └── context_manager.py       # all .context/*.md operations
├── agents/
│   ├── __init__.py
│   └── agents.py                # 7 specialist agents
└── tools/
    ├── __init__.py
    └── file_tools.py            # sandboxed filesystem ops
```

---

## Troubleshooting

**Streamlit app won't open** — run `streamlit run app.py` and open the URL it prints. On WSL2, use the `Network URL` (e.g. `http://172.x.x.x:8501`) if `localhost` doesn't resolve in your Windows browser.

**`ConnectionError` on `localhost:11434`** — Ollama isn't running. Start with `ollama serve`.

**`model not found`** — pull the missing model (see step 3 above). E.g. `ollama pull qwen2.5-coder:7b`.

**Pipeline hangs on the same error** — open `.context/ERRORS.md`, add a hint inside the latest
entry, and the next debug step will use it. Worst case, edit the source file directly.

**Out of VRAM** — set `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_KEEP_ALIVE=30s` so models unload
between agents.

**Want a different code model?** — edit `agents/agents.py` and change the `model` class variable
(e.g. `CodeAgent.model = "qwen2.5-coder:3b"`). Pull it first with `ollama pull`.

---

## What this is NOT

- A cloud deployment system (it builds code; it does not deploy it)
- A replacement for a senior engineer on novel algorithmic work
- A real-time collaboration platform
- A model-training harness — inference only
