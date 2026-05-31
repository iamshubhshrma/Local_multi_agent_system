"""
run.py — CLI entry point and LangGraph pipeline definition.

Usage:
    python run.py --goal "Build a FastAPI todo API" --workspace ./my_project \
        --stack "Python, FastAPI, SQLite" --constraints "no async"

The pipeline:

    orchestrate → route → [code|db|test|docs] → exec ──→ route (ok)
                                                    └──→ debug → exec (fail, retry < MAX)
                                                    └──→ route (fail, retry = MAX, skip)
                                                    └──→ END (error budget exhausted)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, TypedDict

# ---------------------------------------------------------------------- #
# Make sure local imports work when running this file directly.
# ---------------------------------------------------------------------- #
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.agents import build_agent  # noqa: E402
from core.context_manager import ContextManager  # noqa: E402

# LangGraph is the orchestrator. It is the only "real" dependency beyond requests.
try:
    from langgraph.graph import StateGraph, END
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "LangGraph is required.  Install with: pip install -r requirements.txt"
    ) from e


# ---------------------------------------------------------------------- #
# Tunables
# ---------------------------------------------------------------------- #
OLLAMA_BASE = "http://localhost:11434"
MAX_RETRIES_PER_TASK = 3
MAX_TOTAL_ERRORS = 12


# ---------------------------------------------------------------------- #
# Pipeline state
# ---------------------------------------------------------------------- #
class AgentState(TypedDict, total=False):
    goal: str
    workspace: str
    stack: str
    constraints: str
    plan: dict
    current_task: dict
    completed_tasks: list[str]
    failed_tasks: list[dict]
    retry_count: int
    last_result: dict
    phase: str
    done: bool
    error_budget: int
    next_action: str  # "advance" | "debug" | "abort" — set by exec_node
    resume: bool      # True when restarting an interrupted run


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def _next_task(plan: dict, completed: list[str]) -> dict | None:
    """Return the next subtask whose dependencies are all completed."""
    for st in plan.get("subtasks", []):
        if st["id"] in completed:
            continue
        deps = st.get("depends_on", []) or []
        if all(d in completed for d in deps):
            return st
    return None


def _summarise_status(state: AgentState) -> dict:
    """Build the data passed to ContextManager.update_status."""
    plan = state.get("plan") or {}
    subtasks = plan.get("subtasks", [])
    completed = state.get("completed_tasks", [])
    failed_ids = [f["id"] for f in state.get("failed_tasks", [])]

    completed_lines = [
        f"[{s['id']}] {s.get('agent', '?')}: {s.get('description', '')}"
        for s in subtasks
        if s["id"] in completed
    ]
    in_progress_lines = []
    cur = state.get("current_task") or {}
    if cur:
        in_progress_lines.append(
            f"[{cur.get('id', '?')}] {cur.get('agent', '?')}: {cur.get('description', '')}"
        )
    blocked_lines = [
        f"[{s['id']}] depends_on={s.get('depends_on', [])}"
        for s in subtasks
        if s["id"] not in completed
        and any(d not in completed for d in (s.get("depends_on") or []))
    ]
    next_lines = []
    nxt = _next_task(plan, completed)
    if nxt:
        next_lines.append(f"[{nxt['id']}] {nxt.get('agent', '?')}: {nxt.get('description', '')}")

    return {
        "phase": state.get("phase", "building"),
        "completed": completed_lines,
        "in_progress": in_progress_lines,
        "blocked": blocked_lines + [f"[FAILED] {i}" for i in failed_ids],
        "next_steps": next_lines,
    }


def _update_status_file(state: AgentState) -> None:
    ctx = ContextManager(state["workspace"])
    s = _summarise_status(state)
    ctx.update_status(
        phase=s["phase"],
        completed=s["completed"],
        in_progress=s["in_progress"],
        blocked=s["blocked"],
        next_steps=s["next_steps"],
        agent="pipeline",
    )


# ---------------------------------------------------------------------- #
# Nodes
# ---------------------------------------------------------------------- #
def orchestrate_node(state: AgentState) -> AgentState:
    plan_path = Path(state["workspace"]) / ".context" / "PLAN.json"

    # On resume, reload the saved plan instead of calling the LLM again.
    if state.get("resume") and plan_path.exists():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            print("[pipeline] resume: loaded existing plan from .context/PLAN.json")
        except Exception:
            plan = {}
    else:
        plan = {}

    if not plan.get("subtasks"):
        orch = build_agent("orchestrator", state["workspace"], ollama_base=OLLAMA_BASE)
        plan = orch.run(
            goal=state["goal"],
            stack=state.get("stack", ""),
            constraints=state.get("constraints", ""),
        )
        # Persist plan so future --resume runs can reload it.
        try:
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        except Exception:
            pass

    new_state: AgentState = {
        **state,
        "plan": plan,
        "completed_tasks": state.get("completed_tasks", []) or [],
        "failed_tasks": state.get("failed_tasks", []) or [],
        "retry_count": 0,
        "phase": plan.get("phase", "building"),
        "done": False,
        "error_budget": state.get("error_budget", MAX_TOTAL_ERRORS),
    }
    _update_status_file(new_state)
    return new_state


def route_task_node(state: AgentState) -> AgentState:
    """Select the next runnable subtask; mark done if none remain."""
    plan = state.get("plan") or {}
    completed = list(state.get("completed_tasks", []))
    nxt = _next_task(plan, completed)
    if nxt is None:
        new_state: AgentState = {
            **state,
            "current_task": {},
            "done": True,
            "phase": "complete",
            "retry_count": 0,
        }
    else:
        # Strip workspace dir name prefix from files_involved once, here, so all
        # downstream nodes (writer agents, exec, debug) see workspace-relative paths.
        workspace_name = Path(state["workspace"]).name
        clean_files = [
            f[len(workspace_name) + 1:] if f.startswith(workspace_name + "/") else f
            for f in (nxt.get("files_involved") or [])
        ]
        nxt = {**nxt, "files_involved": clean_files}
        new_state = {
            **state,
            "current_task": nxt,
            "retry_count": 0,
            "phase": "building",
        }
    _update_status_file(new_state)
    return new_state


def _run_writer(agent_name: str) -> Any:
    """Return a node function for code/db/test/docs agents."""

    def _node(state: AgentState) -> AgentState:
        task = state.get("current_task") or {}
        agent = build_agent(agent_name, state["workspace"], ollama_base=OLLAMA_BASE)
        result = agent.run(
            task_description=task.get("description", ""),
            files_involved=task.get("files_involved", []),
        )
        new_state: AgentState = {**state, "last_result": result}
        _update_status_file(new_state)
        return new_state

    return _node


code_node = _run_writer("code")
db_node = _run_writer("db")
test_node = _run_writer("test")
docs_node = _run_writer("docs")


def exec_node(state: AgentState) -> AgentState:
    """
    Run verification for the current task and decide the pipeline's next move.

    All state bookkeeping (mark complete, mark failed, decrement budget) happens
    here so that ``should_debug`` can remain a pure routing function.
    """
    task = state.get("current_task") or {}
    files = task.get("files_involved") or []

    # Pick a default verification command based on the task kind.
    default_cmd: str | None = None
    agent_kind = task.get("agent")

    if agent_kind == "test":
        default_cmd = "python -m pytest -q"
    elif agent_kind in ("code", "db", "docs"):
        py_files = [f for f in files if f.endswith(".py")]
        if len(py_files) == 1:
            # Run directly to catch runtime/import errors, then lint for undefined
            # names (F821) and unused imports (F401) — both silent under py_compile.
            default_cmd = f"python {py_files[0]} && ruff check --select F401,F821 {py_files[0]}"
        elif py_files:
            joined = " ".join(py_files)
            default_cmd = f"python -m py_compile {joined} && ruff check --select F401,F821 {joined}"
        else:
            # Non-Python files (SQL, JS, MD, Java…): just confirm they were written.
            existing = [f for f in files if f]
            if existing:
                default_cmd = "ls " + " ".join(f'"{f}"' for f in existing[:5])
            else:
                default_cmd = "echo 'task complete'"

    ex = build_agent("exec", state["workspace"], ollama_base=OLLAMA_BASE)
    if agent_kind == "exec":
        result = ex.run(task=task)
    else:
        result = ex.run(task=task, command=default_cmd)

    # If exec produced nothing (no default + LLM couldn't decide), treat as no-op success.
    if not result.get("command") and agent_kind != "exec":
        result = {**result, "ok": True, "stderr": "", "stdout": "(no verification command)"}

    completed = list(state.get("completed_tasks", []))
    failed = list(state.get("failed_tasks", []))
    retry_count = state.get("retry_count", 0)
    error_budget = state.get("error_budget", MAX_TOTAL_ERRORS)
    cid = task.get("id")
    next_action: str

    if result.get("ok"):
        if cid and cid not in completed:
            completed.append(cid)
        next_action = "advance"
    elif error_budget <= 0:
        next_action = "abort"
    elif retry_count < MAX_RETRIES_PER_TASK:
        next_action = "debug"
    else:
        # Out of retries — record failure, unblock dependents by counting complete.
        if cid:
            failed.append(
                {
                    "id": cid,
                    "agent": agent_kind,
                    "stderr": (result.get("stderr", "") or "")[-500:],
                }
            )
            if cid not in completed:
                completed.append(cid)
        error_budget -= 1
        next_action = "advance"

    new_state: AgentState = {
        **state,
        "last_result": result,
        "completed_tasks": completed,
        "failed_tasks": failed,
        "error_budget": error_budget,
        "next_action": next_action,
    }
    _update_status_file(new_state)
    return new_state


def debug_node(state: AgentState) -> AgentState:
    task = state.get("current_task") or {}
    last = state.get("last_result") or {}
    files = task.get("files_involved") or []

    dbg = build_agent("debug", state["workspace"], ollama_base=OLLAMA_BASE)
    result = dbg.run(
        error=last.get("stderr", "") or last.get("stdout", ""),
        files=files,
        command=last.get("command", ""),
    )
    new_state: AgentState = {
        **state,
        "last_result": result,
        "retry_count": state.get("retry_count", 0) + 1,
        "phase": "debugging",
    }
    _update_status_file(new_state)
    return new_state


# ---------------------------------------------------------------------- #
# Conditional edges
# ---------------------------------------------------------------------- #
def route_agent(state: AgentState) -> str:
    """After route_task_node: pick the agent node for the current task, or END."""
    if state.get("done"):
        return "end"
    task = state.get("current_task") or {}
    agent = task.get("agent")
    if agent in {"code", "db", "test", "docs"}:
        return agent
    if agent == "exec":
        return "exec"
    # Unknown agent — treat as no-op skip.
    return "skip"


def should_debug(state: AgentState) -> str:
    """Pure routing function — reads the ``next_action`` flag set by exec_node."""
    return state.get("next_action", "advance")


def skip_node(state: AgentState) -> AgentState:
    """No-op node used when the orchestrator emitted an unknown agent name."""
    cur = state.get("current_task") or {}
    cid = cur.get("id")
    if cid and cid not in state.get("completed_tasks", []):
        state["completed_tasks"].append(cid)
    return {**state, "last_result": {"ok": True, "skipped": True}}


# ---------------------------------------------------------------------- #
# Build the graph
# ---------------------------------------------------------------------- #
def build_graph() -> Any:
    g = StateGraph(AgentState)

    g.add_node("orchestrate", orchestrate_node)
    g.add_node("route", route_task_node)
    g.add_node("code", code_node)
    g.add_node("db", db_node)
    g.add_node("test", test_node)
    g.add_node("docs", docs_node)
    g.add_node("exec", exec_node)
    g.add_node("debug", debug_node)
    g.add_node("skip", skip_node)

    g.set_entry_point("orchestrate")

    g.add_edge("orchestrate", "route")

    g.add_conditional_edges(
        "route",
        route_agent,
        {
            "code": "code",
            "db": "db",
            "test": "test",
            "docs": "docs",
            "exec": "exec",
            "skip": "skip",
            "end": END,
        },
    )

    # writer agents → exec for verification
    for writer in ("code", "db", "test", "docs"):
        g.add_edge(writer, "exec")

    # skip immediately routes back
    g.add_edge("skip", "route")

    # exec → debug | route | END
    g.add_conditional_edges(
        "exec",
        should_debug,
        {
            "advance": "route",
            "debug": "debug",
            "abort": END,
        },
    )

    # debug always retries exec
    g.add_edge("debug", "exec")

    return g.compile()


# ---------------------------------------------------------------------- #
# CLI
# ---------------------------------------------------------------------- #
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Local multi-agent SLM pipeline that builds a project from a goal.",
    )
    p.add_argument("--goal", required=True, help="Plain-English description of the project.")
    p.add_argument(
        "--workspace",
        required=True,
        help="Output directory for the generated project (created if missing).",
    )
    p.add_argument("--stack", default="", help="Comma-separated tech stack hint.")
    p.add_argument("--constraints", default="", help="Free-text constraints.")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run: reload plan + completed tasks from the workspace.",
    )
    p.add_argument(
        "--ollama",
        default=OLLAMA_BASE,
        help=f"Ollama API base URL (default: {OLLAMA_BASE}).",
    )
    p.add_argument(
        "--max-retries",
        type=int,
        default=MAX_RETRIES_PER_TASK,
        help=f"Max debug retries per task (default: {MAX_RETRIES_PER_TASK}).",
    )
    p.add_argument(
        "--error-budget",
        type=int,
        default=MAX_TOTAL_ERRORS,
        help=f"Total error budget before pipeline aborts (default: {MAX_TOTAL_ERRORS}).",
    )
    p.add_argument(
        "--recursion-limit",
        type=int,
        default=200,
        help="LangGraph recursion limit (default: 200).",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    # Apply CLI overrides at module level so route logic sees them.
    global MAX_RETRIES_PER_TASK, MAX_TOTAL_ERRORS, OLLAMA_BASE
    MAX_RETRIES_PER_TASK = args.max_retries
    MAX_TOTAL_ERRORS = args.error_budget
    OLLAMA_BASE = args.ollama.rstrip("/")

    workspace = str(Path(args.workspace).resolve())
    Path(workspace).mkdir(parents=True, exist_ok=True)

    # Load prior run state when resuming.
    completed_tasks: list[str] = []
    failed_tasks: list[dict] = []
    if args.resume:
        summary_path = Path(workspace) / ".context" / "RUN_SUMMARY.json"
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                completed_tasks = summary.get("completed_tasks", [])
                failed_tasks = summary.get("failed_tasks", [])
                print(f"[pipeline] resume: {len(completed_tasks)} completed, {len(failed_tasks)} failed tasks loaded")
            except Exception:
                pass

    print(f"┌─ Multi-Agent Pipeline ────────────────────────────────────")
    print(f"│ Goal       : {args.goal}")
    print(f"│ Workspace  : {workspace}")
    print(f"│ Stack      : {args.stack or '(unspecified)'}")
    print(f"│ Constraints: {args.constraints or '(none)'}")
    print(f"│ Ollama     : {OLLAMA_BASE}")
    if args.resume:
        print(f"│ Resume     : {len(completed_tasks)} tasks already done")
    print(f"└───────────────────────────────────────────────────────────")

    graph = build_graph()
    initial: AgentState = {
        "goal": args.goal,
        "workspace": workspace,
        "stack": args.stack,
        "constraints": args.constraints,
        "completed_tasks": completed_tasks,
        "failed_tasks": failed_tasks,
        "retry_count": 0,
        "phase": "planning",
        "done": False,
        "resume": args.resume,
        "error_budget": MAX_TOTAL_ERRORS,
    }

    t0 = time.monotonic()
    try:
        final_state = graph.invoke(initial, config={"recursion_limit": args.recursion_limit})
    except Exception as e:  # noqa: BLE001
        print(f"\n[pipeline] aborted with exception: {e}", file=sys.stderr)
        return 2
    elapsed = time.monotonic() - t0

    # Final summary
    completed = final_state.get("completed_tasks", [])
    failed = final_state.get("failed_tasks", [])
    plan = final_state.get("plan") or {}
    total = len(plan.get("subtasks", []))
    print()
    print(f"┌─ Done in {elapsed:.1f}s ─────────────────────────────────────")
    print(f"│ Completed: {len(completed)}/{total}")
    print(f"│ Failed   : {len(failed)}")
    print(f"│ Phase    : {final_state.get('phase')}")
    if failed:
        print(f"│ Failed task IDs: {[f['id'] for f in failed]}")
    print(f"└──────────────────────────────────────────────────────────")
    print()
    print(f"Inspect the run with:")
    print(f"  cat {workspace}/.context/STATUS.md")
    print(f"  cat {workspace}/.context/DECISIONS.md")
    print(f"  cat {workspace}/.context/ERRORS.md")

    # Optional machine-readable summary
    summary_path = Path(workspace) / ".context" / "RUN_SUMMARY.json"
    try:
        summary_path.write_text(
            json.dumps(
                {
                    "goal": args.goal,
                    "stack": args.stack,
                    "constraints": args.constraints,
                    "elapsed_seconds": round(elapsed, 2),
                    "completed_tasks": completed,
                    "failed_tasks": failed,
                    "phase": final_state.get("phase"),
                    "total_tasks": total,
                },
                indent=2,
            )
        )
    except Exception:  # noqa: BLE001
        pass

    # Auto-commit generated project to git if the pipeline completed without total failure.
    if final_state.get("phase") == "complete":
        _git_commit(workspace, args.goal)

    return 0 if not failed else 1


def _git_commit(workspace: str, goal: str) -> None:
    """Init a git repo in the workspace and commit all generated files."""
    import subprocess as sp

    def run(cmd: str) -> bool:
        r = sp.run(cmd, shell=True, cwd=workspace, capture_output=True, text=True)
        return r.returncode == 0

    try:
        if not (Path(workspace) / ".git").exists():
            run("git init -q")
            # Write a minimal .gitignore so __pycache__ and .venv stay out.
            gi = Path(workspace) / ".gitignore"
            if not gi.exists():
                gi.write_text("__pycache__/\n.venv/\n*.pyc\n.context/snapshots/\n")
        run("git add -A")
        short_goal = goal[:60].replace('"', "'")
        committed = run(f'git commit -q -m "Initial commit: {short_goal}"')
        if committed:
            print(f"[git] committed workspace to local repo in {workspace}")
        else:
            print("[git] nothing new to commit (workspace already up-to-date)")
    except Exception as e:  # noqa: BLE001
        print(f"[git] skipped (error: {e})")


if __name__ == "__main__":
    raise SystemExit(main())
