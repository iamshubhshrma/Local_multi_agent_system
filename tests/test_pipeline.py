"""
Tests for run.py — LangGraph pipeline routing and state machine logic.

All Ollama calls are mocked via requests.post so no real LLM is needed.
"""
import json
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, ".")
from run import (
    _next_task,
    _summarise_status,
    AgentState,
    build_graph,
    route_agent,
    should_debug,
    skip_node,
)


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
def mock_post(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"message": {"content": json.dumps(payload)}}
    return resp


MINIMAL_PLAN = {
    "plan_summary": "test plan",
    "subtasks": [
        {
            "id": "t1",
            "agent": "code",
            "description": "Create src/main.py",
            "depends_on": [],
            "files_involved": ["src/main.py"],
        },
        {
            "id": "t2",
            "agent": "test",
            "description": "Write tests",
            "depends_on": ["t1"],
            "files_involved": ["tests/test_main.py"],
        },
        {
            "id": "t3",
            "agent": "docs",
            "description": "Write README",
            "depends_on": ["t1"],
            "files_involved": ["README.md"],
        },
    ],
    "phase": "building",
    "next_task_id": "t1",
}


# ------------------------------------------------------------------ #
# _next_task
# ------------------------------------------------------------------ #
class TestNextTask:
    def test_returns_first_unblocked(self):
        nxt = _next_task(MINIMAL_PLAN, [])
        assert nxt["id"] == "t1"

    def test_skips_completed(self):
        nxt = _next_task(MINIMAL_PLAN, ["t1"])
        assert nxt["id"] in ("t2", "t3")  # both are now unblocked

    def test_blocked_not_returned(self):
        # t2 depends on t1, which is not yet complete
        plan = {
            "subtasks": [
                {"id": "t1", "depends_on": [], "agent": "code", "description": "d", "files_involved": []},
                {"id": "t2", "depends_on": ["t1"], "agent": "test", "description": "d", "files_involved": []},
            ]
        }
        nxt = _next_task(plan, [])
        assert nxt["id"] == "t1"

    def test_all_done_returns_none(self):
        nxt = _next_task(MINIMAL_PLAN, ["t1", "t2", "t3"])
        assert nxt is None

    def test_empty_plan_returns_none(self):
        assert _next_task({}, []) is None


# ------------------------------------------------------------------ #
# route_agent
# ------------------------------------------------------------------ #
class TestRouteAgent:
    def _state(self, agent: str, done: bool = False) -> AgentState:
        return AgentState(
            goal="g",
            workspace="/tmp",
            plan=MINIMAL_PLAN,
            current_task={"id": "t1", "agent": agent},
            completed_tasks=[],
            failed_tasks=[],
            retry_count=0,
            last_result={},
            phase="building",
            done=done,
            error_budget=12,
            next_action="advance",
        )

    def test_routes_to_code(self):
        assert route_agent(self._state("code")) == "code"

    def test_routes_to_db(self):
        assert route_agent(self._state("db")) == "db"

    def test_routes_to_test(self):
        assert route_agent(self._state("test")) == "test"

    def test_routes_to_docs(self):
        assert route_agent(self._state("docs")) == "docs"

    def test_routes_to_exec(self):
        assert route_agent(self._state("exec")) == "exec"

    def test_unknown_agent_routes_to_skip(self):
        assert route_agent(self._state("review")) == "skip"

    def test_done_routes_to_end(self):
        assert route_agent(self._state("code", done=True)) == "end"


# ------------------------------------------------------------------ #
# should_debug
# ------------------------------------------------------------------ #
class TestShouldDebug:
    def test_advance(self):
        state = AgentState(next_action="advance")
        assert should_debug(state) == "advance"

    def test_debug(self):
        state = AgentState(next_action="debug")
        assert should_debug(state) == "debug"

    def test_abort(self):
        state = AgentState(next_action="abort")
        assert should_debug(state) == "abort"

    def test_default_advance(self):
        assert should_debug(AgentState()) == "advance"


# ------------------------------------------------------------------ #
# skip_node
# ------------------------------------------------------------------ #
class TestSkipNode:
    def test_marks_task_complete(self):
        state = AgentState(
            current_task={"id": "tx"},
            completed_tasks=[],
        )
        new_state = skip_node(state)
        assert "tx" in new_state["completed_tasks"]
        assert new_state["last_result"]["skipped"] is True

    def test_does_not_duplicate(self):
        state = AgentState(
            current_task={"id": "tx"},
            completed_tasks=["tx"],
        )
        new_state = skip_node(state)
        assert new_state["completed_tasks"].count("tx") == 1


# ------------------------------------------------------------------ #
# _summarise_status
# ------------------------------------------------------------------ #
class TestSummariseStatus:
    def test_completed_in_summary(self):
        state = AgentState(
            plan=MINIMAL_PLAN,
            completed_tasks=["t1"],
            failed_tasks=[],
            current_task={"id": "t2", "agent": "test", "description": "tests"},
            phase="building",
        )
        s = _summarise_status(state)
        assert any("t1" in line for line in s["completed"])
        assert any("t2" in line for line in s["in_progress"])


# ------------------------------------------------------------------ #
# Full pipeline — end-to-end with mocked LLM
# ------------------------------------------------------------------ #
class TestFullPipeline:
    """
    Runs the LangGraph from orchestrate through to END with:
    - Orchestrator returns a single code task
    - Code agent writes a file
    - Exec agent runs `true` (exits 0, so advance)
    - Pipeline marks done
    """

    ORCH_PLAN = {
        "plan_summary": "hello world",
        "subtasks": [
            {
                "id": "t1",
                "agent": "code",
                "description": "Create src/hello.py",
                "depends_on": [],
                "files_involved": ["src/hello.py"],
            }
        ],
        "phase": "building",
        "next_task_id": "t1",
    }

    CODE_RESPONSE = {
        "thinking": "write hello.py",
        "files": [
            {
                "path": "src/hello.py",
                "action": "create",
                "content": "print('hello')\n",
            }
        ],
        "notes": "done",
    }

    # Exec gets a default py_compile command (no LLM call needed)
    # because exec_node sets default_cmd for "code" tasks with .py files.

    def _mock_post(self, call_count_holder: list, url: str, **kwargs):
        """Return orchestrator plan on first call, code response on second."""
        n = call_count_holder[0]
        call_count_holder[0] += 1
        resp = MagicMock()
        resp.status_code = 200
        payload = self.ORCH_PLAN if n == 0 else self.CODE_RESPONSE
        resp.json.return_value = {"message": {"content": json.dumps(payload)}}
        return resp

    def test_pipeline_completes(self, tmp_path):
        graph = build_graph()
        count = [0]

        with patch("requests.post", side_effect=lambda url, **kw: self._mock_post(count, url, **kw)):
            final = graph.invoke(
                {
                    "goal": "hello world",
                    "workspace": str(tmp_path),
                    "stack": "Python",
                    "constraints": "",
                    "completed_tasks": [],
                    "failed_tasks": [],
                    "retry_count": 0,
                    "phase": "planning",
                    "done": False,
                    "error_budget": 12,
                },
                config={"recursion_limit": 50},
            )
        assert final["phase"] == "complete"
        assert final["done"] is True
        assert "t1" in final["completed_tasks"]

    def test_pipeline_creates_workspace_files(self, tmp_path):
        graph = build_graph()
        count = [0]

        with patch("requests.post", side_effect=lambda url, **kw: self._mock_post(count, url, **kw)):
            graph.invoke(
                {
                    "goal": "hello world",
                    "workspace": str(tmp_path),
                    "stack": "",
                    "constraints": "",
                    "completed_tasks": [],
                    "failed_tasks": [],
                    "retry_count": 0,
                    "phase": "planning",
                    "done": False,
                    "error_budget": 12,
                },
                config={"recursion_limit": 50},
            )
        assert (tmp_path / "src/hello.py").exists()
        assert (tmp_path / ".context/STATUS.md").exists()
        assert (tmp_path / ".context/PROJECT.md").exists()
