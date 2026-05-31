"""
Tests for agents/agents.py — all seven specialist agents.

Ollama is mocked at the requests.post level so no real LLM is needed.
"""
import json
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, ".")
from agents.agents import (
    OrchestratorAgent,
    CodeAgent,
    DebugAgent,
    ExecAgent,
    DBAgent,
    TestAgent,
    DocsAgent,
    build_agent,
    AGENT_CLASSES,
)
from core.base_agent import BaseAgent, OllamaError


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
def make_ollama_response(payload: dict | list | str) -> MagicMock:
    """Return a mock requests.Response that yields payload as the LLM message."""
    if isinstance(payload, (dict, list)):
        content = json.dumps(payload)
    else:
        content = payload
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"message": {"content": content}}
    return mock_resp


def make_agent(cls, tmp_path):
    return cls(str(tmp_path), ollama_base="http://mock:11434", verbose=False)


# ------------------------------------------------------------------ #
# BaseAgent._parse_json
# ------------------------------------------------------------------ #
class TestParseJson:
    def test_plain_json(self):
        assert BaseAgent._parse_json('{"a": 1}') == {"a": 1}

    def test_fenced_json(self):
        raw = '```json\n{"x": 2}\n```'
        assert BaseAgent._parse_json(raw) == {"x": 2}

    def test_preamble_then_json(self):
        raw = "Here is the plan:\n\n{\"ok\": true}"
        assert BaseAgent._parse_json(raw) == {"ok": True}

    def test_array(self):
        assert BaseAgent._parse_json("[1, 2, 3]") == [1, 2, 3]

    def test_invalid_returns_empty(self):
        assert BaseAgent._parse_json("not json at all") == {}

    def test_none_returns_empty(self):
        assert BaseAgent._parse_json(None) == {}

    def test_fenced_no_language(self):
        raw = "```\n{\"k\": \"v\"}\n```"
        assert BaseAgent._parse_json(raw) == {"k": "v"}


# ------------------------------------------------------------------ #
# BaseAgent._call_llm error paths
# ------------------------------------------------------------------ #
class TestCallLlmErrors:
    def test_non_200_raises(self, tmp_path):
        agent = make_agent(CodeAgent, tmp_path)
        bad = MagicMock()
        bad.status_code = 500
        bad.text = "internal server error"
        with patch("requests.post", return_value=bad):
            with pytest.raises(OllamaError, match="500"):
                agent._call_llm("hello")

    def test_empty_content_raises(self, tmp_path):
        agent = make_agent(CodeAgent, tmp_path)
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"message": {"content": ""}}
        with patch("requests.post", return_value=resp):
            with pytest.raises(OllamaError, match="Empty response"):
                agent._call_llm("hello")

    def test_connection_error_raises(self, tmp_path):
        import requests as req_lib
        agent = make_agent(CodeAgent, tmp_path)
        with patch("requests.post", side_effect=req_lib.RequestException("refused")):
            with pytest.raises(OllamaError, match="request failed"):
                agent._call_llm("hello")


# ------------------------------------------------------------------ #
# OrchestratorAgent
# ------------------------------------------------------------------ #
class TestOrchestratorAgent:
    GOOD_PLAN = {
        "plan_summary": "Build a simple Python project",
        "subtasks": [
            {
                "id": "t1",
                "agent": "code",
                "description": "Create src/main.py",
                "depends_on": [],
                "files_involved": ["src/main.py"],
            }
        ],
        "phase": "building",
        "next_task_id": "t1",
    }

    def test_returns_plan(self, tmp_path):
        agent = make_agent(OrchestratorAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response(self.GOOD_PLAN)):
            plan = agent.run(goal="Build a hello world app")
        assert "subtasks" in plan
        assert plan["subtasks"][0]["id"] == "t1"

    def test_fallback_on_bad_json(self, tmp_path):
        agent = make_agent(OrchestratorAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response("not json")):
            plan = agent.run(goal="Build something")
        assert "subtasks" in plan
        assert len(plan["subtasks"]) > 0

    def test_creates_project_md(self, tmp_path):
        agent = make_agent(OrchestratorAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response(self.GOOD_PLAN)):
            agent.run(goal="Test goal", stack="Python")
        assert (tmp_path / ".context/PROJECT.md").exists()

    def test_writes_decisions_md(self, tmp_path):
        agent = make_agent(OrchestratorAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response(self.GOOD_PLAN)):
            agent.run(goal="Test goal")
        assert (tmp_path / ".context/DECISIONS.md").exists()


# ------------------------------------------------------------------ #
# CodeAgent
# ------------------------------------------------------------------ #
class TestCodeAgent:
    GOOD_RESPONSE = {
        "thinking": "I will create main.py",
        "files": [
            {
                "path": "src/main.py",
                "action": "create",
                "content": "print('hello')\n",
            }
        ],
        "notes": "Created entry point",
    }

    def test_writes_file(self, tmp_path):
        agent = make_agent(CodeAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response(self.GOOD_RESPONSE)):
            result = agent.run("Create src/main.py", files_involved=["src/main.py"])
        assert result["ok"]
        assert (tmp_path / "src/main.py").exists()
        assert len(result["written"]) == 1

    def test_patch_action(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src/main.py").write_text("x = 1\n")
        agent = make_agent(CodeAgent, tmp_path)
        patch_resp = {
            "thinking": "patch",
            "files": [
                {
                    "path": "src/main.py",
                    "action": "patch",
                    "old_str": "x = 1",
                    "new_str": "x = 2",
                }
            ],
            "notes": "",
        }
        with patch("requests.post", return_value=make_ollama_response(patch_resp)):
            result = agent.run("Patch src/main.py")
        assert result["ok"]
        assert "x = 2" in (tmp_path / "src/main.py").read_text()

    def test_bad_json_returns_no_writes(self, tmp_path):
        agent = make_agent(CodeAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response("not json")):
            result = agent.run("Create something")
        assert result["written"] == []


# ------------------------------------------------------------------ #
# DebugAgent
# ------------------------------------------------------------------ #
class TestDebugAgent:
    def test_applies_patch(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src/app.py").write_text("imoprt os\n")
        agent = make_agent(DebugAgent, tmp_path)
        debug_resp = {
            "root_cause": "Typo in import",
            "fix_description": "Fixed typo",
            "patches": [
                {
                    "path": "src/app.py",
                    "old_str": "imoprt os",
                    "new_str": "import os",
                }
            ],
            "confidence": "high",
            "retry_suggested": False,
        }
        with patch("requests.post", return_value=make_ollama_response(debug_resp)):
            result = agent.run(
                error="SyntaxError: invalid syntax",
                files=["src/app.py"],
                command="python src/app.py",
            )
        assert result["ok"]
        assert "import os" in (tmp_path / "src/app.py").read_text()
        assert result["confidence"] == "high"

    def test_no_patches_on_bad_json(self, tmp_path):
        agent = make_agent(DebugAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response("garbage")):
            result = agent.run(error="some error")
        assert result["patches_applied"] == []

    def test_logs_error_to_context(self, tmp_path):
        agent = make_agent(DebugAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response({})):
            agent.run(error="ImportError: missing")
        assert (tmp_path / ".context/ERRORS.md").exists()


# ------------------------------------------------------------------ #
# ExecAgent
# ------------------------------------------------------------------ #
class TestExecAgent:
    def test_runs_true_command(self, tmp_path):
        agent = make_agent(ExecAgent, tmp_path)
        result = agent.run(command="true")
        assert result["ok"]
        assert result["exit_code"] == 0

    def test_runs_false_command(self, tmp_path):
        agent = make_agent(ExecAgent, tmp_path)
        result = agent.run(command="false")
        assert not result["ok"]
        assert result["exit_code"] != 0

    def test_llm_decides_command(self, tmp_path):
        agent = make_agent(ExecAgent, tmp_path)
        llm_resp = {"command": "echo hello", "reason": "test"}
        with patch("requests.post", return_value=make_ollama_response(llm_resp)):
            result = agent.run(task={"description": "test task", "files_involved": []})
        assert result["ok"]
        assert "hello" in result["stdout"]

    def test_no_command_returns_failure(self, tmp_path):
        agent = make_agent(ExecAgent, tmp_path)
        llm_resp = {"command": "", "reason": ""}
        with patch("requests.post", return_value=make_ollama_response(llm_resp)):
            result = agent.run(task={"description": "nothing"})
        assert not result["ok"]
        assert result["command"] == ""

    def test_safety_block_sudo(self, tmp_path):
        agent = make_agent(ExecAgent, tmp_path)
        result = agent.run(command="sudo rm -rf /")
        assert not result["ok"]
        assert "Refused" in result["stderr"]

    def test_timeout(self, tmp_path):
        agent = make_agent(ExecAgent, tmp_path)
        agent.TIMEOUT = 1
        result = agent.run(command="sleep 10")
        assert not result["ok"]
        assert result["exit_code"] == 124


# ------------------------------------------------------------------ #
# DBAgent
# ------------------------------------------------------------------ #
class TestDBAgent:
    def test_writes_schema_files(self, tmp_path):
        agent = make_agent(DBAgent, tmp_path)
        db_resp = {
            "schema_description": "Simple users table",
            "files": [
                {
                    "path": "db/migrations/001_init.sql",
                    "content": "CREATE TABLE users (id INTEGER PRIMARY KEY);\n",
                },
                {
                    "path": "src/models.py",
                    "content": "from sqlalchemy.orm import DeclarativeBase\n",
                },
            ],
            "notes": "no constraints",
        }
        with patch("requests.post", return_value=make_ollama_response(db_resp)):
            result = agent.run("Create users table")
        assert result["ok"]
        assert (tmp_path / "db/migrations/001_init.sql").exists()
        assert (tmp_path / "src/models.py").exists()

    def test_logs_decision(self, tmp_path):
        agent = make_agent(DBAgent, tmp_path)
        db_resp = {
            "schema_description": "Orders table",
            "files": [],
            "notes": "",
        }
        with patch("requests.post", return_value=make_ollama_response(db_resp)):
            agent.run("Create orders table")
        assert (tmp_path / ".context/DECISIONS.md").exists()


# ------------------------------------------------------------------ #
# TestAgent
# ------------------------------------------------------------------ #
class TestTestAgent:
    def test_writes_test_file(self, tmp_path):
        agent = make_agent(TestAgent, tmp_path)
        test_resp = {
            "test_files": [
                {
                    "path": "tests/test_main.py",
                    "content": "def test_hello():\n    assert True\n",
                }
            ],
            "coverage_notes": "covers happy path",
        }
        with patch("requests.post", return_value=make_ollama_response(test_resp)):
            result = agent.run("Write tests for main.py")
        assert result["ok"]
        assert (tmp_path / "tests/test_main.py").exists()

    def test_bad_json_no_writes(self, tmp_path):
        agent = make_agent(TestAgent, tmp_path)
        with patch("requests.post", return_value=make_ollama_response("not json")):
            result = agent.run("Write tests")
        assert result["written"] == []


# ------------------------------------------------------------------ #
# DocsAgent
# ------------------------------------------------------------------ #
class TestDocsAgent:
    def test_writes_readme(self, tmp_path):
        agent = make_agent(DocsAgent, tmp_path)
        docs_resp = {
            "files": [
                {
                    "path": "README.md",
                    "action": "create",
                    "content": "# My Project\n",
                }
            ],
            "notes": "basic readme",
        }
        with patch("requests.post", return_value=make_ollama_response(docs_resp)):
            result = agent.run("Write README.md")
        assert result["ok"]
        assert (tmp_path / "README.md").exists()

    def test_patch_action(self, tmp_path):
        (tmp_path / "README.md").write_text("# Old Title\n")
        agent = make_agent(DocsAgent, tmp_path)
        docs_resp = {
            "files": [
                {
                    "path": "README.md",
                    "action": "patch",
                    "old_str": "# Old Title",
                    "new_str": "# New Title",
                }
            ],
            "notes": "",
        }
        with patch("requests.post", return_value=make_ollama_response(docs_resp)):
            result = agent.run("Update README title")
        assert result["ok"]
        assert "# New Title" in (tmp_path / "README.md").read_text()


# ------------------------------------------------------------------ #
# build_agent factory
# ------------------------------------------------------------------ #
class TestBuildAgent:
    def test_all_agents_buildable(self, tmp_path):
        for name in AGENT_CLASSES:
            agent = build_agent(name, str(tmp_path), ollama_base="http://mock:11434")
            assert isinstance(agent, BaseAgent)

    def test_unknown_agent_raises(self, tmp_path):
        with pytest.raises(KeyError, match="unknown_agent"):
            build_agent("unknown_agent", str(tmp_path))
