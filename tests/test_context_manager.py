"""Tests for core/context_manager.py — all markdown context operations."""
import pytest
from core.context_manager import ContextManager


@pytest.fixture
def ctx(tmp_path):
    return ContextManager(str(tmp_path))


# ------------------------------------------------------------------ #
# Layout creation
# ------------------------------------------------------------------ #
def test_layout_created(tmp_path):
    ctx = ContextManager(str(tmp_path))
    assert (tmp_path / ".context").is_dir()
    assert (tmp_path / ".context/agents").is_dir()
    assert (tmp_path / ".context/snapshots").is_dir()


# ------------------------------------------------------------------ #
# init_project / read_project
# ------------------------------------------------------------------ #
class TestProject:
    def test_creates_project_md(self, ctx, tmp_path):
        ctx.init_project("Build a todo app", stack="Python, FastAPI")
        content = ctx.read_project()
        assert "Build a todo app" in content
        assert "FastAPI" in content

    def test_idempotent(self, ctx):
        ctx.init_project("goal 1")
        ctx.init_project("goal 2")
        # Second call must not overwrite
        assert "goal 1" in ctx.read_project()
        assert "goal 2" not in ctx.read_project()

    def test_constraints_in_output(self, ctx):
        ctx.init_project("g", constraints="no async")
        assert "no async" in ctx.read_project()


# ------------------------------------------------------------------ #
# update_status / read_status / snapshots
# ------------------------------------------------------------------ #
class TestStatus:
    def test_update_and_read(self, ctx):
        ctx.update_status(
            phase="building",
            completed=["[t1] code: main.py"],
            in_progress=["[t2] test: tests"],
        )
        s = ctx.read_status()
        assert "building" in s
        assert "t1" in s
        assert "t2" in s

    def test_snapshot_created(self, ctx, tmp_path):
        ctx.update_status(phase="planning")
        snaps = list((tmp_path / ".context/snapshots").iterdir())
        assert len(snaps) == 1
        assert snaps[0].name.startswith("STATUS_")

    def test_prune_keeps_20(self, ctx, tmp_path):
        for i in range(25):
            ctx.update_status(phase=f"step-{i}")
        snaps = list((tmp_path / ".context/snapshots").iterdir())
        assert len(snaps) <= 20

    def test_empty_sections(self, ctx):
        ctx.update_status(phase="testing")
        s = ctx.read_status()
        assert "_none_" in s  # empty completed / in_progress


# ------------------------------------------------------------------ #
# log_decision / read_decisions
# ------------------------------------------------------------------ #
class TestDecisions:
    def test_append_creates_file(self, ctx, tmp_path):
        ctx.log_decision("Use SQLite", "SQLite is default", rationale="zero config")
        assert (tmp_path / ".context/DECISIONS.md").exists()

    def test_multiple_entries_accumulated(self, ctx):
        ctx.log_decision("D1", "dec1")
        ctx.log_decision("D2", "dec2")
        content = ctx.read_decisions()
        assert "D1" in content
        assert "D2" in content

    def test_decision_is_append_only(self, ctx):
        ctx.log_decision("First", "first decision")
        ctx.log_decision("Second", "second decision")
        d = ctx.read_decisions()
        assert d.index("First") < d.index("Second")


# ------------------------------------------------------------------ #
# log_error / resolve_last_error / read_recent_errors
# ------------------------------------------------------------------ #
class TestErrors:
    def test_log_creates_file(self, ctx, tmp_path):
        ctx.log_error("exec", "ImportError: no module")
        assert (tmp_path / ".context/ERRORS.md").exists()

    def test_error_is_open(self, ctx):
        ctx.log_error("exec", "TypeError")
        assert "🟡 open" in ctx.fs.read_file(".context/ERRORS.md")["content"]

    def test_resolve_marks_resolved(self, ctx):
        ctx.log_error("exec", "SyntaxError", status="open")
        ctx.resolve_last_error("fixed missing colon")
        content = ctx.fs.read_file(".context/ERRORS.md")["content"]
        assert "✅ resolved" in content
        assert "fixed missing colon" in content

    def test_resolve_no_open_error(self, ctx):
        r = ctx.resolve_last_error("fix")
        assert not r["ok"]

    def test_read_recent_returns_last_n(self, ctx):
        for i in range(5):
            ctx.log_error("exec", f"error {i}")
        recent = ctx.read_recent_errors(count=2)
        assert "error 4" in recent
        assert "error 3" in recent
        assert "error 0" not in recent

    def test_error_truncated_at_1500(self, ctx):
        ctx.log_error("exec", "x" * 2000)
        content = ctx.fs.read_file(".context/ERRORS.md")["content"]
        # The stored error block should not exceed the original length by much
        assert "x" * 1500 in content
        assert "x" * 1501 not in content


# ------------------------------------------------------------------ #
# update_agent_context / read_agent_context / patch_agent_context
# ------------------------------------------------------------------ #
class TestAgentContext:
    def test_write_and_read(self, ctx):
        ctx.update_agent_context(
            "code", current_task="write main.py", last_action="wrote 50 lines"
        )
        content = ctx.read_agent_context("code")
        assert "write main.py" in content
        assert "wrote 50 lines" in content

    def test_patch_agent_context(self, ctx):
        ctx.update_agent_context("debug", current_task="fixing bug A")
        ctx.patch_agent_context("debug", "fixing bug A", "fixing bug B")
        assert "fixing bug B" in ctx.read_agent_context("debug")

    def test_missing_agent_returns_empty(self, ctx):
        assert ctx.read_agent_context("nonexistent") == ""


# ------------------------------------------------------------------ #
# build_system_context / build_compact_context
# ------------------------------------------------------------------ #
class TestContextAssembly:
    def test_full_context_sections(self, ctx):
        ctx.init_project("goal")
        ctx.update_status(phase="building")
        ctx.update_agent_context("code", current_task="task")
        block = ctx.build_system_context("code")
        assert "Workspace Tree" in block
        assert "Project" in block
        assert "Current Status" in block
        assert "code" in block

    def test_compact_context_no_tree(self, ctx):
        ctx.update_status(phase="testing")
        block = ctx.build_compact_context("exec")
        assert "Workspace Tree" not in block
        assert "Current Status" in block

    def test_list_context_files(self, ctx):
        ctx.init_project("g")
        ctx.update_status(phase="building")
        r = ctx.list_context_files()
        assert r["ok"]
        paths = [e["path"] for e in r["entries"]]
        assert any("PROJECT.md" in p for p in paths)
        assert any("STATUS.md" in p for p in paths)
