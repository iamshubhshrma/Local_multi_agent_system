"""
Specialist agents.

Each agent is a small subclass of ``BaseAgent`` with:
- a fixed model identifier
- a focused system-prompt suffix declaring its role + output schema
- a ``run`` method that performs its work and updates context

Agents never call one another directly. They communicate by writing files
(source code, context markdown) that subsequent agents read on their next call.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any

from core.base_agent import BaseAgent, OllamaError


# ====================================================================== #
# 1. Orchestrator
# ====================================================================== #
class OrchestratorAgent(BaseAgent):
    name = "orchestrator"
    model = "qwen2.5:7b"
    use_compact_context = False

    def _agent_instructions(self) -> str:
        return (
            "You are the ORCHESTRATOR for a multi-agent code generation pipeline.\n"
            "Your job is to take a project goal and decompose it into an ordered, "
            "dependency-aware sequence of subtasks. Each subtask is assigned to "
            "exactly one specialist agent.\n\n"
            "Available specialist agents:\n"
            "- `code`  : writes/refactors source files\n"
            "- `db`    : designs DB schemas + ORM models + migrations\n"
            "- `test`  : writes pytest tests for existing source\n"
            "- `docs`  : writes README, docstrings, comments\n"
            "- `exec`  : runs a shell command (auto-invoked after every code agent)\n"
            "- `debug` : invoked automatically when exec fails — do NOT plan debug tasks\n\n"
            "OUTPUT — return ONLY valid JSON matching this schema (no prose):\n"
            "{\n"
            '  "plan_summary": "string",\n'
            '  "subtasks": [\n'
            '    {"id": "t1",\n'
            '     "agent": "code|db|test|docs|exec",\n'
            '     "description": "specific, single-file when possible",\n'
            '     "depends_on": ["t0"],\n'
            '     "files_involved": ["src/main.py"]}\n'
            "  ],\n"
            '  "phase": "planning|building|testing|debugging|complete",\n'
            '  "next_task_id": "t1"\n'
            "}\n\n"
            "Rules:\n"
            "1. Use stable IDs (t1, t2, ...) and refer to them in depends_on.\n"
            "2. Order matters: DB/scaffolding first, then code, then tests, then docs.\n"
            "3. Keep subtask descriptions concrete enough that a small model can act.\n"
            "4. Prefer small, single-file tasks over giant batches.\n"
            "5. File paths in files_involved MUST be relative to the workspace root. "
            "Do NOT include the workspace directory name. For example: 'src/main.py', NOT 'myproject/src/main.py'.\n"
            "6. Only include a `db` agent task when the goal explicitly requires a database or "
            "persistent storage. Do NOT add `db` tasks for simple scripts, functions, or utilities.\n"
            "7. `docs` agent tasks must ONLY produce markdown files (README.md, docs/*.md). "
            "Do NOT assign docstring or inline-comment tasks to the docs agent — those belong to the code agent.\n"
            "8. For `test` agent tasks, list the SOURCE files to be tested in `files_involved` "
            "(e.g. 'src/factorial.py'), NOT the test output file. The test agent reads source files "
            "to understand what to import and test.\n"
        )

    def run(self, goal: str, stack: str = "", constraints: str = "") -> dict:
        # Make sure PROJECT.md exists before planning.
        self.ctx.init_project(goal=goal, stack=stack, constraints=constraints, agent=self.name)

        prompt = (
            f"PROJECT GOAL:\n{goal}\n\n"
            f"TECH STACK: {stack or 'unspecified'}\n"
            f"CONSTRAINTS: {constraints or 'none'}\n\n"
            "Produce a plan covering scaffolding, source code, database (if applicable), "
            "tests, and documentation. Return the JSON described in your instructions."
        )
        plan = self._call_llm_json(prompt, required_keys=["subtasks", "phase"])

        if not isinstance(plan, dict) or "subtasks" not in plan:
            plan = self._fallback_plan(goal)

        # Update STATUS.md from the plan.
        next_id = plan.get("next_task_id") or (plan["subtasks"][0]["id"] if plan["subtasks"] else "")
        self.ctx.update_status(
            phase=plan.get("phase", "planning"),
            completed=[],
            in_progress=[],
            blocked=[],
            next_steps=[f"[{s['id']}] {s['agent']}: {s['description']}" for s in plan["subtasks"][:5]],
            agent=self.name,
        )
        self.ctx.update_agent_context(
            self.name,
            current_task="Planning",
            working_on=plan.get("plan_summary", "decomposed goal into subtasks"),
            notes=f"Next task: {next_id}",
            last_action=f"Produced plan with {len(plan['subtasks'])} subtasks",
        )
        self.ctx.log_decision(
            title="Initial project plan",
            decision=plan.get("plan_summary", "initial decomposition"),
            rationale="Generated by Orchestrator from project goal",
            agent=self.name,
        )
        return plan

    @staticmethod
    def _fallback_plan(goal: str) -> dict:
        """Minimal plan returned if LLM output is unparseable."""
        return {
            "plan_summary": f"Fallback minimal plan for: {goal[:80]}",
            "subtasks": [
                {
                    "id": "t1",
                    "agent": "code",
                    "description": "Scaffold project entry point",
                    "depends_on": [],
                    "files_involved": ["src/main.py"],
                },
                {
                    "id": "t2",
                    "agent": "docs",
                    "description": "Write a README.md describing the project",
                    "depends_on": ["t1"],
                    "files_involved": ["README.md"],
                },
            ],
            "phase": "building",
            "next_task_id": "t1",
        }


# ====================================================================== #
# 2. Code Agent
# ====================================================================== #
class CodeAgent(BaseAgent):
    name = "code"
    model = "qwen2.5-coder:7b"
    use_compact_context = False

    def _agent_instructions(self) -> str:
        return (
            "You are the CODE agent. You write or modify source files.\n\n"
            "OUTPUT — return ONLY valid JSON (no prose):\n"
            "{\n"
            '  "thinking": "brief plan",\n'
            '  "files": [\n'
            '    {"path": "src/main.py",\n'
            '     "action": "create|overwrite|patch",\n'
            '     "content": "full file content (for create/overwrite)",\n'
            '     "old_str": "exact substring (for patch only)",\n'
            '     "new_str": "replacement (for patch only)"}\n'
            "  ],\n"
            '  "notes": "string — short summary for the next agent"\n'
            "}\n\n"
            "Rules:\n"
            "- Never leave TODO comments or placeholder stubs.\n"
            "- Always include error handling for I/O and network operations.\n"
            "- If you introduce a new dependency, also patch requirements.txt to add it.\n"
            "- For patch actions, old_str must appear in the file exactly once.\n"
            "- Keep each file under 400 lines; split if needed.\n"
        )

    def run(self, task_description: str, files_involved: list[str] | None = None) -> dict:
        files_involved = files_involved or []

        # Build a context block of any existing files we'll modify.
        existing_blocks: list[str] = []
        for f in files_involved:
            if self.exists(f):
                content = self.read(f)
                existing_blocks.append(f"### `{f}` (current)\n```\n{content[:4000]}\n```")
        existing_block = "\n\n".join(existing_blocks) or "_(no existing files to consider)_"

        prompt = (
            f"TASK: {task_description}\n\n"
            f"FILES INVOLVED: {files_involved or '(decide yourself)'}\n\n"
            f"EXISTING FILES:\n{existing_block}\n\n"
            "Return the JSON response described in your instructions."
        )

        result = self._call_llm_json(prompt, required_keys=["files"])
        files = result.get("files", []) or []

        written: list[dict] = []
        errors: list[str] = []
        for entry in files:
            if not isinstance(entry, dict) or "path" not in entry:
                errors.append(f"Skipped malformed file entry: {entry!r}")
                continue
            path = entry["path"]
            action = (entry.get("action") or "create").lower()
            if action == "patch":
                r = self.fs.patch_file(path, entry.get("old_str", ""), entry.get("new_str", ""))
            else:
                r = self.fs.write_file(path, entry.get("content", ""), overwrite=True)
            if r.get("ok"):
                written.append({"path": path, "action": action})
            else:
                errors.append(f"{path}: {r.get('error')}")

        self.ctx.update_agent_context(
            self.name,
            current_task=task_description,
            working_on=", ".join(f["path"] for f in written) or "(no files written)",
            notes=result.get("notes", ""),
            last_action=f"Wrote {len(written)} file(s); {len(errors)} error(s)",
        )

        if errors:
            self.ctx.log_error(
                self.name,
                error="\n".join(errors),
                file=", ".join(files_involved),
                command="(code-write)",
                status="open",
            )

        return {
            "ok": not errors or len(written) > 0,
            "written": written,
            "errors": errors,
            "notes": result.get("notes", ""),
            "thinking": result.get("thinking", ""),
        }


# ====================================================================== #
# 3. Debug Agent
# ====================================================================== #
class DebugAgent(BaseAgent):
    name = "debug"
    model = "qwen2.5-coder:7b"
    use_compact_context = False
    MAX_RETRIES = 4

    def _agent_instructions(self) -> str:
        return (
            "You are the DEBUG agent. Given a stderr/exit error and the contents of "
            "relevant source files, produce the MINIMUM patches needed to fix the issue.\n\n"
            "OUTPUT — return ONLY valid JSON (no prose):\n"
            "{\n"
            '  "root_cause": "string",\n'
            '  "fix_description": "string",\n'
            '  "patches": [\n'
            '    {"path": "src/models.py",\n'
            '     "old_str": "exact substring to replace (omit to rewrite whole file)",\n'
            '     "new_str": "replacement or full file content if old_str omitted"}\n'
            "  ],\n"
            '  "confidence": "high|medium|low",\n'
            '  "retry_suggested": false\n'
            "}\n\n"
            "Rules:\n"
            "- Prefer surgical patches (old_str + new_str) over full rewrites.\n"
            "- old_str must match the file exactly (whitespace included).\n"
            "- If you cannot match old_str exactly, omit old_str and set new_str to the complete corrected file.\n"
            "- If you are not confident, set confidence=low and retry_suggested=true.\n"
            "- Never guess wildly — emit a minimal patch with low confidence rather than wrong code.\n"
            "- If the error mentions `pytest.mock` or `patch` not defined, fix it by adding "
            "`from unittest.mock import patch, MagicMock` at the top of the test file. "
            "`pytest.mock` does not exist — use `unittest.mock` instead.\n"
        )

    def run(self, error: str, files: list[str] | None = None, command: str = "") -> dict:
        files = files or []

        file_blocks: list[str] = []
        for f in files:
            if self.exists(f):
                file_blocks.append(f"### `{f}`\n```\n{self.read(f)[:4000]}\n```")
        file_block = "\n\n".join(file_blocks) or "_(no source files supplied)_"

        prompt = (
            f"FAILING COMMAND: `{command or '(unspecified)'}`\n\n"
            f"ERROR OUTPUT:\n```\n{(error or '')[:3000]}\n```\n\n"
            f"RELEVANT FILES:\n{file_block}\n\n"
            "Return the JSON described in your instructions."
        )

        # Log the error before attempting a fix.
        self.ctx.log_error(
            agent="exec→debug",
            error=error,
            file=", ".join(files),
            command=command,
            status="open",
        )

        result = self._call_llm_json(prompt, required_keys=["patches"])
        patches = result.get("patches", []) or []
        applied: list[dict] = []
        patch_errors: list[str] = []
        for p in patches:
            if not isinstance(p, dict):
                continue
            path = p.get("path")
            old = p.get("old_str", "")
            new = p.get("new_str", "")
            if not path:
                patch_errors.append(f"Malformed patch (no path): {p!r}")
                continue
            if old:
                r = self.fs.patch_file(path, old, new)
            elif new and new.count("\n") >= 2:
                # Full rewrite — allow any file type; require at least 3 lines.
                r = self.fs.write_file(path, new, overwrite=True)
            else:
                patch_errors.append(
                    f"{path}: old_str empty and new_str too short for safe rewrite — skipped"
                )
                continue
            if r.get("ok"):
                applied.append({"path": path, "diff": r.get("diff", "")})
            else:
                patch_errors.append(f"{path}: {r.get('error')}")

        fix_desc = result.get("fix_description", "(no description)")
        if applied:
            self.ctx.resolve_last_error(fix_description=fix_desc)

        self.ctx.update_agent_context(
            self.name,
            current_task="Diagnosing failure",
            working_on=", ".join(p["path"] for p in applied) or "(no patches applied)",
            notes=(
                f"Root cause: {result.get('root_cause', '?')} | "
                f"Confidence: {result.get('confidence', '?')}"
            ),
            last_action=(
                f"Applied {len(applied)}/{len(patches)} patches"
                + (f"; errors: {patch_errors}" if patch_errors else "")
            ),
        )

        return {
            "ok": len(applied) > 0 and not patch_errors,
            "root_cause": result.get("root_cause", ""),
            "fix_description": fix_desc,
            "patches_applied": applied,
            "patch_errors": patch_errors,
            "confidence": result.get("confidence", "low"),
            "retry_suggested": bool(result.get("retry_suggested", False)),
        }


# ====================================================================== #
# 4. Exec Agent
# ====================================================================== #
class ExecAgent(BaseAgent):
    name = "exec"
    model = "qwen2.5-coder:3b"
    use_compact_context = True
    TIMEOUT = 60

    def _agent_instructions(self) -> str:
        return (
            "You are the EXEC agent. Given a task, return the SINGLE shell command "
            "that should be run from the workspace root to verify or perform it.\n\n"
            "OUTPUT — return ONLY valid JSON (no prose):\n"
            '{ "command": "the shell command", "reason": "1-line explanation" }\n\n'
            "Rules:\n"
            "- Use only commands available in a standard developer environment.\n"
            "- All file paths in the command must be relative to the workspace root.\n"
            "- For Python files: use `python <file>` (single file) or `python -m py_compile <files>`.\n"
            "- NEVER run `python -m py_compile` on non-Python files (.sql, .js, .ts, .java, .md, .json). "
            "For SQL files use `echo 'SQL written'`. For JS/TS use `node --check <file>` or `echo 'JS written'`. "
            "For Java use `javac <file>` if available, else `echo 'Java written'`. For markdown use `echo 'docs written'`.\n"
            "- Only run `python -m pytest -q` if test files (test_*.py or *_test.py) already exist. "
            "If no test files exist yet, use `echo 'no tests yet'` instead.\n"
            "- For installs, use `pip install -r requirements.txt` or `npm install`.\n"
            "- Do NOT use sudo, rm -rf, or anything that writes outside the workspace.\n"
            "- One command per call.\n"
        )

    def run(self, task: dict | None = None, command: str | None = None) -> dict:
        """Execute either an explicit ``command`` or one decided by the LLM from ``task``."""
        if command is None:
            task = task or {}
            description = task.get("description", "")
            files = task.get("files_involved", [])
            prompt = (
                f"TASK: {description}\n"
                f"FILES INVOLVED: {files}\n\n"
                "Return the JSON described in your instructions."
            )
            try:
                raw = self._call_llm(prompt, reset_conversation=True)
                decision = self._parse_json(raw) or {}
            except OllamaError as e:
                decision = {}
                self.ctx.log_error(self.name, str(e), command="(llm)", status="open")
            command = (decision.get("command") if isinstance(decision, dict) else None) or ""

        command = (command or "").strip()
        if not command:
            self.ctx.update_agent_context(
                self.name, last_action="No command produced; nothing to run"
            )
            return {
                "ok": False,
                "command": "",
                "exit_code": -1,
                "stdout": "",
                "stderr": "No command produced",
                "working_dir": str(self.fs.root),
            }

        # Safety check: refuse anything that tries to leave the workspace.
        forbidden = ("sudo ", "rm -rf /", "rm -rf ~", "shutdown", ":(){", "mkfs", "dd if=")
        if any(tok in command for tok in forbidden):
            return self._safety_block(command)

        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.fs.root),
                capture_output=True,
                text=True,
                timeout=self.TIMEOUT,
            )
            ok = proc.returncode == 0
            stdout = proc.stdout
            stderr = proc.stderr
            code = proc.returncode
        except subprocess.TimeoutExpired as e:
            ok = False
            stdout = (e.stdout or "") if isinstance(e.stdout, str) else ""
            stderr = f"Timeout after {self.TIMEOUT}s: {e}"
            code = 124
        except Exception as e:  # noqa: BLE001
            ok = False
            stdout = ""
            stderr = f"subprocess raised: {e}"
            code = -1

        self.ctx.update_agent_context(
            self.name,
            current_task=(task or {}).get("description", "") if task else "(direct command)",
            working_on=command,
            notes=f"exit={code}",
            last_action=(stdout[-300:] + stderr[-300:])[-500:],
        )

        if not ok:
            self.ctx.log_error(
                self.name,
                error=stderr or "(no stderr)",
                command=command,
                status="open",
            )

        return {
            "ok": ok,
            "command": command,
            "exit_code": code,
            "stdout": stdout,
            "stderr": stderr,
            "working_dir": str(self.fs.root),
        }

    def _safety_block(self, command: str) -> dict:
        msg = f"Refused unsafe command: {command}"
        self.ctx.log_error(self.name, msg, command=command, status="skipped")
        return {
            "ok": False,
            "command": command,
            "exit_code": -1,
            "stdout": "",
            "stderr": msg,
            "working_dir": str(self.fs.root),
        }


# ====================================================================== #
# 5. DB Agent
# ====================================================================== #
class DBAgent(BaseAgent):
    name = "db"
    model = "qwen2.5-coder:7b"
    use_compact_context = False

    def _agent_instructions(self) -> str:
        return (
            "You are the DB agent. You design database schemas and produce SQL "
            "migrations and ORM models. Default: SQLite + SQLAlchemy 2.x.\n\n"
            "OUTPUT — return ONLY valid JSON (no prose):\n"
            "{\n"
            '  "schema_description": "string",\n'
            '  "files": [\n'
            '    {"path": "db/migrations/001_init.sql", "content": "..."},\n'
            '    {"path": "src/models.py",             "content": "..."}\n'
            "  ],\n"
            '  "notes": "indexes, constraints, warnings"\n'
            "}\n\n"
            "Rules:\n"
            "- Migrations are additive — never DROP existing tables/columns unless asked.\n"
            "- Use SQLAlchemy 2.x DeclarativeBase / Mapped[...] style.\n"
            "- Connection string: sqlite:///db/app.db (relative to workspace).\n"
        )

    def run(self, task_description: str, files_involved: list[str] | None = None) -> dict:
        files_involved = files_involved or []
        existing = []
        for f in files_involved:
            if self.exists(f):
                existing.append(f"### `{f}`\n```\n{self.read(f)[:3000]}\n```")
        existing_block = "\n\n".join(existing) or "_(no existing schema files)_"

        prompt = (
            f"TASK: {task_description}\n\n"
            f"EXISTING SCHEMA FILES:\n{existing_block}\n\n"
            "Return the JSON response described in your instructions."
        )
        result = self._call_llm_json(prompt, required_keys=["files"])
        written: list[dict] = []
        errors: list[str] = []
        for entry in result.get("files", []) or []:
            if not isinstance(entry, dict) or "path" not in entry:
                continue
            r = self.fs.write_file(entry["path"], entry.get("content", ""), overwrite=True)
            if r.get("ok"):
                written.append({"path": entry["path"]})
            else:
                errors.append(f"{entry['path']}: {r.get('error')}")

        if result.get("schema_description"):
            self.ctx.log_decision(
                title="Database schema",
                decision=result["schema_description"],
                rationale="Generated by DB agent",
                agent=self.name,
            )

        self.ctx.update_agent_context(
            self.name,
            current_task=task_description,
            working_on=", ".join(f["path"] for f in written),
            notes=result.get("notes", ""),
            last_action=f"Wrote {len(written)} schema file(s)",
        )
        return {
            "ok": not errors or len(written) > 0,
            "written": written,
            "errors": errors,
            "schema_description": result.get("schema_description", ""),
            "notes": result.get("notes", ""),
        }


# ====================================================================== #
# 6. Test Agent
# ====================================================================== #
class TestAgent(BaseAgent):
    name = "test"
    model = "qwen2.5-coder:7b"
    use_compact_context = True

    def _agent_instructions(self) -> str:
        return (
            "You are the TEST agent. Given source files, generate `pytest` tests.\n\n"
            "OUTPUT — return ONLY valid JSON (no prose):\n"
            "{\n"
            '  "test_files": [\n'
            '    {"path": "tests/test_main.py", "content": "..."}\n'
            "  ],\n"
            '  "coverage_notes": "what is and is not covered"\n'
            "}\n\n"
            "Rules:\n"
            "- Cover happy path, edge cases, and at least one error condition per function.\n"
            "- Mock filesystem and network I/O using pytest fixtures (monkeypatch / tmp_path).\n"
            "- Always place tests under `tests/`.\n"
            "- Use plain `assert` style; no unittest classes.\n"
            "- IMPORTANT: In the JSON string values, use \\n for newlines. "
            "Never use triple-quotes (\"\"\" or ''') inside a JSON string — they break JSON parsing.\n"
            "- IMPORTANT: `pytest.mock` does not exist. "
            "If you need mocking, add `from unittest.mock import patch, MagicMock` at the top. "
            "Never call `patch(...)` without this import.\n"
            "- IMPORTANT: If the source file is a CLI script (no importable functions, just top-level code), "
            "test it using `subprocess.run([sys.executable, 'path/to/script.py'], capture_output=True, text=True)`. "
            "Do NOT call `main()` unless `main` is actually defined and importable in the source file.\n"
            "- NEVER write `'...'` or `\"...\"` as placeholder content. "
            "Always write complete, runnable test code with real assert statements.\n"
            "- ALWAYS add the correct import for every function you test. "
            "Derive the import from the source file path: e.g., 'src/factorial.py' → "
            "`from src.factorial import factorial`. Never call a function without importing it.\n"
        )

    def run(self, task_description: str, files_involved: list[str] | None = None) -> dict:
        files_involved = files_involved or []
        source_blocks = []
        discovered_paths: list[str] = []
        for f in files_involved:
            if self.exists(f) and f.endswith(".py") and not f.startswith("tests/"):
                source_blocks.append(f"### `{f}`\n```\n{self.read(f)[:4000]}\n```")
                discovered_paths.append(f)

        # If the orchestrator didn't supply source files, auto-discover Python source files.
        if not source_blocks:
            for candidate_dir in ("src", "."):
                listing = self.fs.list_directory(candidate_dir)
                for entry in listing.get("entries", []):
                    p = entry.get("path", "")
                    if p.endswith(".py") and not p.startswith("tests/") and self.exists(p):
                        source_blocks.append(f"### `{p}`\n```\n{self.read(p)[:4000]}\n```")
                        discovered_paths.append(p)
                if source_blocks:
                    break

        source_block = "\n\n".join(source_blocks) or "_(no source files found)_"

        # Pre-build import lines so we can inject them if the model forgets.
        # e.g. 'src/factorial.py' → 'from src.factorial import *'
        auto_imports = []
        for p in discovered_paths:
            module = p[:-3].replace("/", ".")  # strip .py, / → .
            auto_imports.append(f"from {module} import *")

        prompt = (
            f"TASK: {task_description}\n\n"
            f"SOURCE FILES:\n{source_block}\n\n"
            "IMPORTANT: For each source file shown above, add the correct import at the top "
            "of your test file. Example: for '### `src/factorial.py`' add "
            "`from src.factorial import factorial`.\n\n"
            "Return the JSON described in your instructions."
        )
        result = self._call_llm_json(prompt, required_keys=["test_files"])
        written: list[dict] = []
        errors: list[str] = []
        for entry in result.get("test_files", []) or []:
            if not isinstance(entry, dict) or "path" not in entry:
                continue
            content = entry.get("content", "")
            # Reject placeholder content — model wrote "..." or similar stub.
            if not content or content.strip() in ("...", "# placeholder", "pass"):
                errors.append(f"{entry['path']}: placeholder content rejected")
                continue
            # Inject any missing source imports so tests can actually call the functions.
            for imp in auto_imports:
                module = imp.split()[1]  # 'from MODULE import *' → MODULE
                if module not in content:
                    content = imp + "\n" + content
            r = self.fs.write_file(entry["path"], content, overwrite=True)
            if r.get("ok"):
                written.append({"path": entry["path"]})
            else:
                errors.append(f"{entry['path']}: {r.get('error')}")

        self.ctx.update_agent_context(
            self.name,
            current_task=task_description,
            working_on=", ".join(f["path"] for f in written),
            notes=result.get("coverage_notes", ""),
            last_action=f"Wrote {len(written)} test file(s)",
        )
        return {
            "ok": not errors or len(written) > 0,
            "written": written,
            "errors": errors,
            "coverage_notes": result.get("coverage_notes", ""),
        }


# ====================================================================== #
# 7. Docs Agent
# ====================================================================== #
class DocsAgent(BaseAgent):
    name = "docs"
    model = "qwen2.5-coder:7b"
    use_compact_context = False

    def _agent_instructions(self) -> str:
        return (
            "You are the DOCS agent. You write clear, accurate technical documentation: "
            "README.md, docstrings, inline comments for complex logic.\n\n"
            "OUTPUT — return ONLY valid JSON (no prose):\n"
            "{\n"
            '  "files": [\n'
            '    {"path": "README.md",\n'
            '     "action": "create|overwrite|patch",\n'
            '     "content": "full file content (for create/overwrite)",\n'
            '     "old_str": "exact substring (for patch only)",\n'
            '     "new_str": "replacement (for patch only)"}\n'
            "  ],\n"
            '  "notes": "short summary"\n'
            "}\n\n"
            "Rules:\n"
            "- README.md must include: project name, setup, usage, and (if applicable) API/CLI reference.\n"
            "- Keep tone neutral and factual. No marketing fluff. No emojis.\n"
            "- For docstring updates on existing files, use action=patch with surgical old_str/new_str.\n"
            "- Never move or wrap import statements inside docstrings or comments.\n"
            "- IMPORTANT: In JSON string values use \\n for newlines. "
            "Never use triple-quotes (\"\"\" or ''') inside a JSON string.\n"
        )

    def run(self, task_description: str, files_involved: list[str] | None = None) -> dict:
        files_involved = files_involved or []
        existing = []
        for f in files_involved:
            if self.exists(f):
                existing.append(f"### `{f}`\n```\n{self.read(f)[:3000]}\n```")
        existing_block = "\n\n".join(existing) or "_(no existing doc files)_"

        prompt = (
            f"TASK: {task_description}\n\n"
            f"FILES INVOLVED: {files_involved}\n\n"
            f"EXISTING DOC FILES:\n{existing_block}\n\n"
            "Return the JSON described in your instructions."
        )
        raw_result = self._call_llm_json(prompt, required_keys=["files"])
        # phi3.5 sometimes returns a bare list instead of {"files": [...]}.
        if isinstance(raw_result, list):
            result: dict = {"files": raw_result}
        else:
            result = raw_result
        written: list[dict] = []
        errors: list[str] = []
        for entry in result.get("files", []) or []:
            if not isinstance(entry, dict) or "path" not in entry:
                continue
            action = (entry.get("action") or "create").lower()
            if action == "patch":
                r = self.fs.patch_file(
                    entry["path"], entry.get("old_str", ""), entry.get("new_str", "")
                )
            else:
                r = self.fs.write_file(entry["path"], entry.get("content", ""), overwrite=True)
            if r.get("ok"):
                written.append({"path": entry["path"], "action": action})
            else:
                errors.append(f"{entry['path']}: {r.get('error')}")

        self.ctx.update_agent_context(
            self.name,
            current_task=task_description,
            working_on=", ".join(f["path"] for f in written),
            notes=result.get("notes", ""),
            last_action=f"Wrote {len(written)} doc file(s)",
        )
        return {
            "ok": not errors or len(written) > 0,
            "written": written,
            "errors": errors,
            "notes": result.get("notes", ""),
        }


# ====================================================================== #
# Agent registry — used by the pipeline router.
# ====================================================================== #
AGENT_CLASSES: dict[str, type[BaseAgent]] = {
    "orchestrator": OrchestratorAgent,
    "code": CodeAgent,
    "debug": DebugAgent,
    "exec": ExecAgent,
    "db": DBAgent,
    "test": TestAgent,
    "docs": DocsAgent,
}


def build_agent(name: str, workspace_root: str, **kwargs: Any) -> BaseAgent:
    """Factory used by ``run.py`` to instantiate an agent by name."""
    cls = AGENT_CLASSES.get(name)
    if cls is None:
        raise KeyError(f"Unknown agent: {name}")
    return cls(workspace_root, **kwargs)


# Silence unused-import warnings from shlex/Path (kept for downstream extensibility).
_ = (shlex, Path)
