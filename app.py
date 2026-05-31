"""Streamlit frontend for the multi-agent SLM development pipeline."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

# ── constants ─────────────────────────────────────────────────────────────── #
PYTHON = sys.executable
PROJECT_ROOT = Path(__file__).parent
LOG_FILENAME = "run.log"

LANG_MAP: dict[str, str] = {
    "py": "python", "sql": "sql", "md": "markdown",
    "json": "json", "txt": "text", "js": "javascript",
    "ts": "typescript", "html": "html", "css": "css",
    "sh": "bash", "yaml": "yaml", "yml": "yaml",
    "toml": "toml", "ini": "ini",
}

# ── helpers ───────────────────────────────────────────────────────────────── #
def read_safe(path: str | Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, OSError):
        return ""


def workspace_files(ws: str) -> list[str]:
    """Return workspace files excluding .context/, .git/, __pycache__."""
    skip = {".context", ".git", "__pycache__", ".venv", "node_modules"}
    result: list[str] = []
    for root, dirs, files in os.walk(ws):
        dirs[:] = [d for d in dirs if d not in skip]
        rel_root = os.path.relpath(root, ws)
        for f in files:
            result.append(f if rel_root == "." else os.path.join(rel_root, f))
    return sorted(result)


def parse_task_counts(status_md: str) -> tuple[int, int]:
    """Extract (completed, total) from STATUS.md lines like '2/5 tasks'."""
    for line in status_md.splitlines():
        low = line.lower()
        if "completed" in low and "/" in low:
            for token in low.split():
                if "/" in token:
                    try:
                        a, b = token.split("/")
                        return int(a), int(b)
                    except ValueError:
                        pass
    return 0, 0


def build_cmd(
    goal: str, workspace: str, stack: str, constraints: str,
    max_retries: int, error_budget: int, ollama_url: str,
    recursion_limit: int, resume: bool,
) -> list[str]:
    cmd = [
        PYTHON, str(PROJECT_ROOT / "run.py"),
        "--goal", goal,
        "--workspace", workspace,
        "--stack", stack,
        "--constraints", constraints,
        "--max-retries", str(max_retries),
        "--error-budget", str(error_budget),
        "--ollama", ollama_url,
        "--recursion-limit", str(recursion_limit),
    ]
    if resume:
        cmd.append("--resume")
    return cmd


# ── page setup ────────────────────────────────────────────────────────────── #
st.set_page_config(
    page_title="Multi-Agent SLM Pipeline",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🤖 Multi-Agent SLM Pipeline")
st.caption("Fully offline · Local LLMs via Ollama · LangGraph orchestration")

# ── session state defaults ────────────────────────────────────────────────── #
for key, default in [("proc", None), ("log_path", None), ("workspace", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

proc: subprocess.Popen | None = st.session_state.proc
is_running = proc is not None and proc.poll() is None

# ── sidebar ───────────────────────────────────────────────────────────────── #
with st.sidebar:
    st.header("Configuration")

    goal = st.text_area(
        "Goal *",
        placeholder="Build a FastAPI REST API for a book collection with SQLite",
        height=120,
    )
    workspace = st.text_input("Workspace *", value="./output/project")
    stack = st.text_input("Stack", placeholder="Python, FastAPI, SQLAlchemy, pytest")
    constraints = st.text_area(
        "Constraints",
        placeholder="No async. Use SQLite only.",
        height=80,
    )

    with st.expander("Advanced options"):
        max_retries = st.number_input("Debug retries per task", value=3, min_value=1, max_value=10)
        error_budget = st.number_input("Global error budget", value=12, min_value=1, max_value=50)
        recursion_limit = st.number_input("LangGraph recursion limit", value=200, min_value=50, max_value=500)
        ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")
        resume = st.checkbox("Resume previous run (--resume)")

    st.divider()

    col_run, col_stop = st.columns(2)
    run_clicked = col_run.button(
        "▶ Run",
        type="primary",
        disabled=is_running or not goal.strip() or not workspace.strip(),
        use_container_width=True,
    )
    stop_clicked = col_stop.button(
        "■ Stop",
        type="secondary",
        disabled=not is_running,
        use_container_width=True,
    )

    if is_running:
        st.info("Pipeline running…")

    st.divider()
    st.subheader("Model map")
    st.markdown(
        "| Agent | Model |\n|---|---|\n"
        "| Orchestrator | `qwen2.5:7b` |\n"
        "| Code / Debug / DB / Test / Docs | `qwen2.5-coder:7b` |\n"
        "| Exec | `qwen2.5-coder:3b` |"
    )

# ── handle run / stop ─────────────────────────────────────────────────────── #
if run_clicked and goal.strip() and workspace.strip():
    ws_path = Path(workspace)
    ctx_path = ws_path / ".context"
    ctx_path.mkdir(parents=True, exist_ok=True)
    log_path = ctx_path / LOG_FILENAME
    log_fh = open(log_path, "w", encoding="utf-8")  # noqa: WPS515 — kept open by subprocess

    cmd = build_cmd(
        goal, workspace, stack, constraints,
        int(max_retries), int(error_budget), ollama_url,
        int(recursion_limit), resume,
    )
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        cwd=PROJECT_ROOT,
        text=True,
    )
    st.session_state.proc = proc
    st.session_state.log_path = str(log_path)
    st.session_state.workspace = workspace
    is_running = True
    st.rerun()

if stop_clicked and st.session_state.proc is not None:
    st.session_state.proc.terminate()
    is_running = False

# ── main content ──────────────────────────────────────────────────────────── #
ws: str | None = st.session_state.workspace
log_path_str: str | None = st.session_state.log_path

if proc is None and ws is None:
    # ── welcome screen ────────────────────────────────────────────────────── #
    st.info(
        "Enter your project goal in the sidebar, then click **▶ Run**.\n\n"
        "Ollama must be running (`ollama serve`) with the required models pulled."
    )
    with st.expander("Required models (one-time setup)"):
        st.code(
            "ollama pull qwen2.5:7b           # orchestrator\n"
            "ollama pull qwen2.5-coder:7b     # code · debug · db · test · docs\n"
            "ollama pull qwen2.5-coder:3b     # exec",
            language="bash",
        )
    with st.expander("Example goals"):
        st.markdown(
            "- *Build a FastAPI REST API for a personal book collection with SQLite*\n"
            "- *Write a Python CLI tool that converts CSV to JSON with pandas*\n"
            "- *Create a Flask app with user authentication and a PostgreSQL backend*\n"
            "- *Write a Python function that computes factorial and a pytest test for it*"
        )
else:
    # ── status banner ─────────────────────────────────────────────────────── #
    finished = proc is not None and proc.poll() is not None
    exit_code = proc.returncode if finished else None

    if is_running:
        st.info("⏳ Running… (auto-refreshes every 2 s)")
    elif finished:
        if exit_code == 0:
            st.success("✅ Pipeline complete!")
        else:
            st.error(f"Pipeline finished with errors (exit code {exit_code})")

    # ── metrics row ───────────────────────────────────────────────────────── #
    status_md = read_safe(f"{ws}/.context/STATUS.md") if ws else ""
    completed, total = parse_task_counts(status_md)
    errors_md = read_safe(f"{ws}/.context/ERRORS.md") if ws else ""
    error_count = errors_md.count("## [")  # each error starts with a heading

    m1, m2, m3 = st.columns(3)
    m1.metric("Tasks completed", f"{completed}/{total}" if total else "—")
    m2.metric("Errors logged", error_count)
    m3.metric("Status", "Running" if is_running else ("Done" if finished else "Idle"))

    # ── tabs ──────────────────────────────────────────────────────────────── #
    tab_log, tab_status, tab_errors, tab_files = st.tabs(
        ["📋 Live log", "📊 Status", "🔴 Errors", "📁 Generated files"]
    )

    with tab_log:
        log_content = read_safe(log_path_str) if log_path_str else ""
        st.code(log_content or "_(no output yet)_", language="bash")

    with tab_status:
        if status_md:
            st.markdown(status_md)
        else:
            st.info("Status file not yet created.")

    with tab_errors:
        if errors_md.strip():
            st.markdown(errors_md)
        else:
            st.success("No errors recorded.")

    with tab_files:
        if ws and Path(ws).exists():
            all_files = workspace_files(ws)
            # Separate generated files from context files
            gen_files = [f for f in all_files if not f.startswith(".context")]
            ctx_files = [f for f in all_files if f.startswith(".context")]

            if gen_files:
                selected = st.selectbox("View file", gen_files)
                if selected:
                    content = read_safe(Path(ws) / selected)
                    ext = selected.rsplit(".", 1)[-1].lower() if "." in selected else ""
                    st.code(content, language=LANG_MAP.get(ext, "text"))

                with st.expander(f"Context files ({len(ctx_files)})"):
                    ctx_sel = st.selectbox("View context file", ctx_files, key="ctx_sel")
                    if ctx_sel:
                        ctx_content = read_safe(Path(ws) / ctx_sel)
                        st.markdown(ctx_content)
            else:
                st.info("No generated files yet.")
        else:
            st.info("Workspace not created yet.")

    # ── auto-refresh ──────────────────────────────────────────────────────── #
    if is_running:
        time.sleep(2)
        st.rerun()
