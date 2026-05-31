"""
Tests for the four new features added in session 3:
  1. Resume-from-context
  2. Token-budget guard
  3. Ruff linting in exec verification
  4. Git auto-commit
"""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, ".")
from core.context_manager import ContextManager
from run import (
    AgentState,
    _git_commit,
    _next_task,
    build_graph,
    orchestrate_node,
)


# ------------------------------------------------------------------ #
# 1. Resume-from-context
# ------------------------------------------------------------------ #
class TestResume:
    PLAN = {
        "plan_summary": "test",
        "subtasks": [
            {"id": "t1", "agent": "code", "description": "d", "depends_on": [], "files_involved": []},
            {"id": "t2", "agent": "docs", "description": "d", "depends_on": ["t1"], "files_involved": []},
        ],
        "phase": "building",
        "next_task_id": "t1",
    }

    def _summary(self, workspace: Path, completed: list, failed: list) -> None:
        ctx_dir = workspace / ".context"
        ctx_dir.mkdir(parents=True, exist_ok=True)
        (ctx_dir / "RUN_SUMMARY.json").write_text(
            json.dumps({"completed_tasks": completed, "failed_tasks": failed}),
            encoding="utf-8",
        )

    def _plan(self, workspace: Path) -> None:
        ctx_dir = workspace / ".context"
        ctx_dir.mkdir(parents=True, exist_ok=True)
        (ctx_dir / "PLAN.json").write_text(json.dumps(self.PLAN), encoding="utf-8")

    def test_orchestrate_loads_plan_on_resume(self, tmp_path):
        """When resume=True and PLAN.json exists, orchestrate_node skips the LLM."""
        self._plan(tmp_path)
        state = AgentState(
            goal="g", workspace=str(tmp_path), stack="", constraints="",
            completed_tasks=[], failed_tasks=[], retry_count=0,
            phase="planning", done=False, error_budget=12, resume=True,
        )
        with patch("requests.post") as mock_post:
            result = orchestrate_node(state)
        # LLM should NOT have been called.
        mock_post.assert_not_called()
        assert result["plan"]["subtasks"][0]["id"] == "t1"

    def test_orchestrate_calls_llm_when_no_plan_json(self, tmp_path):
        """When resume=True but no PLAN.json exists, orchestrate_node calls the LLM."""
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"message": {"content": json.dumps(self.PLAN)}}
        state = AgentState(
            goal="g", workspace=str(tmp_path), stack="", constraints="",
            completed_tasks=[], failed_tasks=[], retry_count=0,
            phase="planning", done=False, error_budget=12, resume=True,
        )
        with patch("requests.post", return_value=resp):
            result = orchestrate_node(state)
        assert "subtasks" in result["plan"]

    def test_orchestrate_saves_plan_json(self, tmp_path):
        """orchestrate_node writes PLAN.json after an LLM call."""
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"message": {"content": json.dumps(self.PLAN)}}
        state = AgentState(
            goal="g", workspace=str(tmp_path), stack="", constraints="",
            completed_tasks=[], failed_tasks=[], retry_count=0,
            phase="planning", done=False, error_budget=12, resume=False,
        )
        with patch("requests.post", return_value=resp):
            orchestrate_node(state)
        assert (tmp_path / ".context" / "PLAN.json").exists()

    def test_resume_skips_completed_tasks(self, tmp_path):
        """Pipeline with completed_tasks pre-populated skips those tasks."""
        self._plan(tmp_path)
        # Mark t1 as already done so only t2 runs.
        state = AgentState(
            goal="g", workspace=str(tmp_path), stack="", constraints="",
            completed_tasks=["t1"], failed_tasks=[], retry_count=0,
            phase="planning", done=False, error_budget=12, resume=True,
        )
        nxt = _next_task(self.PLAN, ["t1"])
        assert nxt is not None
        assert nxt["id"] == "t2"

    def test_resume_all_done_pipeline_ends(self, tmp_path):
        """If all tasks are already completed on resume, pipeline goes straight to END."""
        self._plan(tmp_path)
        nxt = _next_task(self.PLAN, ["t1", "t2"])
        assert nxt is None


# ------------------------------------------------------------------ #
# 2. Token-budget guard
# ------------------------------------------------------------------ #
class TestTokenBudget:
    def test_context_under_limit_unchanged(self, tmp_path):
        ctx = ContextManager(str(tmp_path))
        ctx.init_project("short goal")
        ctx.update_status(phase="building")
        ctx.update_agent_context("code", current_task="task")
        result = ctx.build_system_context("code")
        assert "short goal" in result
        assert "building" in result

    def test_context_over_limit_trimmed(self, tmp_path, monkeypatch):
        ctx = ContextManager(str(tmp_path))
        ctx.init_project("goal")
        ctx.update_status(phase="building")
        ctx.update_agent_context("code", current_task="task")

        # Lower the budget so even a modest context triggers trimming.
        monkeypatch.setattr(ContextManager, "MAX_CONTEXT_CHARS", 500)

        # Write large agent context directly to force over-budget condition.
        ctx.fs.write_file(".context/agents/code.md", "A" * 1000)

        result = ctx.build_system_context("code")
        assert "trimmed" in result

    def test_compact_context_not_affected(self, tmp_path):
        """build_compact_context is always small — no trimming needed."""
        ctx = ContextManager(str(tmp_path))
        ctx.update_status(phase="testing")
        result = ctx.build_compact_context("exec")
        assert len(result) < ContextManager.MAX_CONTEXT_CHARS


# ------------------------------------------------------------------ #
# 3. Ruff linting in exec verification
# ------------------------------------------------------------------ #
class TestLinting:
    """Verify the default_cmd wiring by exercising exec_node via the graph."""

    PLAN_CODE = {
        "plan_summary": "lint test",
        "subtasks": [
            {
                "id": "t1",
                "agent": "code",
                "description": "Write main.py",
                "depends_on": [],
                "files_involved": ["main.py"],
            }
        ],
        "phase": "building",
        "next_task_id": "t1",
    }

    CODE_CLEAN = {
        "thinking": "",
        "files": [{"path": "main.py", "action": "create", "content": "import datetime\nprint(datetime.date.today())\n"}],
        "notes": "",
    }

    CODE_DIRTY = {
        "thinking": "",
        "files": [{"path": "main.py", "action": "create", "content": "import os\nprint('hello')\n"}],
        "notes": "",
    }

    def _run(self, tmp_path, code_resp):
        orch_resp = MagicMock()
        orch_resp.status_code = 200
        orch_resp.json.return_value = {"message": {"content": json.dumps(self.PLAN_CODE)}}

        code_mock = MagicMock()
        code_mock.status_code = 200
        code_mock.json.return_value = {"message": {"content": json.dumps(code_resp)}}

        calls = [0]

        def side_effect(url, **kw):
            n = calls[0]; calls[0] += 1
            return orch_resp if n == 0 else code_mock

        graph = build_graph()
        with patch("requests.post", side_effect=side_effect):
            return graph.invoke(
                {
                    "goal": "test", "workspace": str(tmp_path), "stack": "", "constraints": "",
                    "completed_tasks": [], "failed_tasks": [], "retry_count": 0,
                    "phase": "planning", "done": False, "error_budget": 12, "resume": False,
                },
                config={"recursion_limit": 50},
            )

    def test_clean_code_passes_linting(self, tmp_path):
        final = self._run(tmp_path, self.CODE_CLEAN)
        assert "t1" in final["completed_tasks"]
        assert final["failed_tasks"] == []

    def test_unused_import_caught_by_ruff(self, tmp_path):
        """Code with unused `import os` should fail ruff F401 → debug fires → task fails after retries."""
        final = self._run(tmp_path, self.CODE_DIRTY)
        # Task ends up in failed_tasks after exhausting retries.
        failed_ids = [f["id"] for f in final["failed_tasks"]]
        assert "t1" in failed_ids


# ------------------------------------------------------------------ #
# 4. Git auto-commit
# ------------------------------------------------------------------ #
class TestGitCommit:
    def test_git_init_and_commit(self, tmp_path):
        (tmp_path / "main.py").write_text("print('hello')\n")
        _git_commit(str(tmp_path), "Write hello world script")
        assert (tmp_path / ".git").exists()
        assert (tmp_path / ".gitignore").exists()

    def test_gitignore_created(self, tmp_path):
        (tmp_path / "main.py").write_text("x = 1\n")
        _git_commit(str(tmp_path), "test")
        content = (tmp_path / ".gitignore").read_text()
        assert "__pycache__" in content

    def test_second_commit_is_no_op(self, tmp_path):
        (tmp_path / "main.py").write_text("x = 1\n")
        _git_commit(str(tmp_path), "first")
        # Second call with no new files should not raise.
        _git_commit(str(tmp_path), "second")
        assert (tmp_path / ".git").exists()

    def test_git_skips_gracefully_on_error(self, tmp_path):
        """If git is unavailable, _git_commit prints a message and returns."""
        import subprocess
        with patch("subprocess.run", side_effect=Exception("git not found")):
            _git_commit(str(tmp_path), "test")  # Must not raise.
