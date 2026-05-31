"""
ContextManager — markdown-based agent memory.

All ``.context/*.md`` operations go through this class. Other modules
must never write context files directly. Files are organised as:

    .context/
        PROJECT.md          (written once; goal, stack, constraints)
        STATUS.md           (overwritten each step + snapshot)
        DECISIONS.md        (append-only architecture log)
        ERRORS.md           (append-only error log)
        agents/<name>.md    (per-agent working memory)
        snapshots/STATUS_<ts>.md   (rolling history, 20 kept)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

from tools.file_tools import FileTools


class ContextManager:
    """Read/write the markdown context files for a workspace."""

    AGENT_NAMES: tuple[str, ...] = (
        "orchestrator",
        "code",
        "debug",
        "exec",
        "db",
        "test",
        "docs",
    )
    SNAPSHOT_KEEP = 20

    def __init__(self, workspace_root: str) -> None:
        self.fs = FileTools(workspace_root)
        self.root = self.fs.root
        self.context_dir = ".context"
        self.agents_dir = f"{self.context_dir}/agents"
        self.snapshots_dir = f"{self.context_dir}/snapshots"
        self._ensure_layout()

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def _ensure_layout(self) -> None:
        self.fs.create_directory(self.context_dir)
        self.fs.create_directory(self.agents_dir)
        self.fs.create_directory(self.snapshots_dir)

    # ------------------------------------------------------------------ #
    # PROJECT.md
    # ------------------------------------------------------------------ #
    def init_project(
        self,
        goal: str,
        stack: str = "",
        constraints: str = "",
        entry_points: str = "",
        agent: str = "orchestrator",
    ) -> dict:
        """Create PROJECT.md. Idempotent — won't overwrite an existing file."""
        path = f"{self.context_dir}/PROJECT.md"
        if self.fs.file_exists(path):
            return {"ok": True, "path": path, "created": False}
        body = (
            "# Project Context\n\n"
            "## Goal\n"
            f"{goal.strip()}\n\n"
            "## Tech Stack\n"
            f"{stack.strip() or 'Unspecified'}\n\n"
            "## Constraints\n"
            f"{constraints.strip() or 'None specified'}\n\n"
            "## Entry Points\n"
            f"{entry_points.strip() or 'TBD'}\n\n"
            "## Amendments\n"
            "_(append amendments below as requirements evolve)_\n"
        )
        result = self.fs.write_file(path, body)
        result["created"] = True
        result["agent"] = agent
        return result

    def read_project(self) -> str:
        r = self.fs.read_file(f"{self.context_dir}/PROJECT.md")
        return r.get("content", "") if r.get("ok") else ""

    # ------------------------------------------------------------------ #
    # STATUS.md (+ snapshots)
    # ------------------------------------------------------------------ #
    def update_status(
        self,
        phase: str,
        completed: Iterable[str] | None = None,
        in_progress: Iterable[str] | None = None,
        blocked: Iterable[str] | None = None,
        next_steps: Iterable[str] | None = None,
        agent: str = "orchestrator",
    ) -> dict:
        completed = list(completed or [])
        in_progress = list(in_progress or [])
        blocked = list(blocked or [])
        next_steps = list(next_steps or [])

        def _section(items: list[str], empty: str) -> str:
            if not items:
                return empty
            return "\n".join(f"- {i}" for i in items)

        body = (
            "# Project Status\n\n"
            f"_Updated: {datetime.now().isoformat(timespec='seconds')} by `{agent}`_\n\n"
            "## Current Phase\n"
            f"{phase}\n\n"
            "## Completed Tasks\n"
            f"{_section(completed, '- _none_')}\n\n"
            "## In Progress\n"
            f"{_section(in_progress, '- _none_')}\n\n"
            "## Blocked\n"
            f"{_section(blocked, '- None')}\n\n"
            "## Next Steps\n"
            f"{_section(next_steps, '- _none_')}\n"
        )
        path = f"{self.context_dir}/STATUS.md"
        result = self.fs.write_file(path, body)

        # snapshot
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_path = f"{self.snapshots_dir}/STATUS_{ts}.md"
        self.fs.write_file(snap_path, body)
        self._prune_snapshots(keep=self.SNAPSHOT_KEEP)
        return result

    def read_status(self) -> str:
        r = self.fs.read_file(f"{self.context_dir}/STATUS.md")
        return r.get("content", "") if r.get("ok") else ""

    def _prune_snapshots(self, keep: int = 20) -> None:
        try:
            snap_dir = self.root / self.snapshots_dir
            if not snap_dir.exists():
                return
            files = sorted(
                [p for p in snap_dir.iterdir() if p.is_file() and p.name.startswith("STATUS_")],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in files[keep:]:
                try:
                    old.unlink()
                except OSError:
                    pass
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ #
    # DECISIONS.md (append-only)
    # ------------------------------------------------------------------ #
    def log_decision(
        self,
        title: str,
        decision: str,
        rationale: str = "",
        agent: str = "orchestrator",
        alternatives: str = "",
    ) -> dict:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = (
            f"\n## [{ts}] {title}\n\n"
            f"**Agent:** {agent}\n"
            f"**Decision:** {decision}\n"
            f"**Rationale:** {rationale or '_(none)_'}\n"
            f"**Alternatives considered:** {alternatives or '_(none)_'}\n"
        )
        path = f"{self.context_dir}/DECISIONS.md"
        if not self.fs.file_exists(path):
            self.fs.write_file(path, "# Architectural Decisions\n")
        return self.fs.append_file(path, entry)

    def read_decisions(self) -> str:
        r = self.fs.read_file(f"{self.context_dir}/DECISIONS.md")
        return r.get("content", "") if r.get("ok") else ""

    # ------------------------------------------------------------------ #
    # ERRORS.md (append-only)
    # ------------------------------------------------------------------ #
    def log_error(
        self,
        agent: str,
        error: str,
        file: str = "",
        command: str = "",
        fix: str = "",
        status: str = "open",
    ) -> dict:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        status_icon = {"open": "🟡 open", "resolved": "✅ resolved", "skipped": "⏭️ skipped"}.get(
            status, status
        )
        truncated = (error or "")[:1500]
        entry = (
            f"\n## [{ts}] Error in {agent}\n\n"
            f"**File:** {file or '_(unspecified)_'}\n"
            f"**Command:** `{command or '_(none)_'}`\n"
            f"**Error:**\n```\n{truncated}\n```\n"
            f"**Fix applied:** {fix or '_(pending)_'}\n"
            f"**Status:** {status_icon}\n"
        )
        path = f"{self.context_dir}/ERRORS.md"
        if not self.fs.file_exists(path):
            self.fs.write_file(path, "# Error Log\n")
        return self.fs.append_file(path, entry)

    def resolve_last_error(self, fix_description: str) -> dict:
        """Mark the most recent open error as resolved."""
        path = f"{self.context_dir}/ERRORS.md"
        r = self.fs.read_file(path)
        if not r.get("ok"):
            return {"ok": False, "error": "ERRORS.md missing"}
        content = r["content"]
        # Find the last "🟡 open" occurrence and replace it with resolved.
        marker = "**Status:** 🟡 open"
        idx = content.rfind(marker)
        if idx == -1:
            return {"ok": False, "error": "No open error to resolve"}
        before = content[:idx]
        after = content[idx + len(marker) :]
        replacement = f"**Status:** ✅ resolved\n**Resolution:** {fix_description}"
        # Also patch the last "**Fix applied:** _(pending)_" above this marker.
        pending = "**Fix applied:** _(pending)_"
        last_pending = before.rfind(pending)
        if last_pending != -1:
            before = (
                before[:last_pending]
                + f"**Fix applied:** {fix_description}"
                + before[last_pending + len(pending) :]
            )
        new_content = before + replacement + after
        return self.fs.write_file(path, new_content)

    def read_recent_errors(self, count: int = 3) -> str:
        r = self.fs.read_file(f"{self.context_dir}/ERRORS.md")
        if not r.get("ok"):
            return ""
        parts = r["content"].split("\n## ")
        # parts[0] is the header; the rest are entries
        entries = parts[1:]
        recent = entries[-count:]
        if not recent:
            return ""
        return "## " + "\n## ".join(recent)

    # ------------------------------------------------------------------ #
    # agents/<name>.md
    # ------------------------------------------------------------------ #
    def _agent_path(self, agent_name: str) -> str:
        return f"{self.agents_dir}/{agent_name}.md"

    def update_agent_context(
        self,
        agent_name: str,
        current_task: str = "",
        working_on: str = "",
        notes: str = "",
        last_action: str = "",
    ) -> dict:
        ts = datetime.now().isoformat(timespec="seconds")
        body = (
            f"# `{agent_name}` Agent Context\n\n"
            f"_Updated: {ts}_\n\n"
            "## Current Task\n"
            f"{current_task or '_(idle)_'}\n\n"
            "## Working On\n"
            f"{working_on or '_(nothing in flight)_'}\n\n"
            "## Notes for Next Step\n"
            f"{notes or '_(none)_'}\n\n"
            "## Last Action\n"
            f"{last_action or '_(none)_'}\n"
        )
        return self.fs.write_file(self._agent_path(agent_name), body)

    def read_agent_context(self, agent_name: str) -> str:
        r = self.fs.read_file(self._agent_path(agent_name))
        return r.get("content", "") if r.get("ok") else ""

    def patch_agent_context(self, agent_name: str, old_str: str, new_str: str) -> dict:
        return self.fs.patch_file(self._agent_path(agent_name), old_str, new_str)

    def list_context_files(self) -> dict:
        return self.fs.list_directory(self.context_dir, recursive=True)

    # ------------------------------------------------------------------ #
    # Context assembly for system prompts
    # ------------------------------------------------------------------ #
    # Approximate char budget for the assembled context block.
    # num_ctx default is 8192 tokens; ~4 chars/token → 32 768 chars total.
    # Reserve half for the task prompt + response; cap context at ~16 000 chars.
    MAX_CONTEXT_CHARS = 16_000

    def build_system_context(self, agent_name: str) -> str:
        tree = self.fs.get_tree(".", max_depth=3) or "_(empty workspace)_"
        project = self.read_project() or "_(PROJECT.md not yet created)_"
        status = self.read_status() or "_(STATUS.md not yet created)_"
        agent_ctx = self.read_agent_context(agent_name) or "_(no agent context yet)_"
        recent_errors = self.read_recent_errors(3) or "_(no recorded errors)_"

        # Trim lowest-priority sections first if we're over budget.
        sections = [tree, project, status, agent_ctx, recent_errors]
        total = sum(len(s) for s in sections)
        if total > self.MAX_CONTEXT_CHARS:
            print(
                f"[context] WARNING: context is {total} chars "
                f"(limit {self.MAX_CONTEXT_CHARS}); trimming errors then agent ctx."
            )
            budget = self.MAX_CONTEXT_CHARS
            # Trim recent_errors first (least critical for planning).
            keep = max(0, budget - sum(len(s) for s in sections[:4]))
            recent_errors = recent_errors[:keep] + ("…[trimmed]" if keep < len(recent_errors) else "")
            total = sum(len(s) for s in [tree, project, status, agent_ctx, recent_errors])
            if total > budget:
                # Trim agent_ctx next.
                keep = max(0, budget - sum(len(s) for s in [tree, project, status, recent_errors]))
                agent_ctx = agent_ctx[:keep] + ("…[trimmed]" if keep < len(agent_ctx) else "")

        return (
            "## 📁 Workspace Tree\n"
            f"```\n{tree}\n```\n\n"
            "## 📋 Project\n"
            f"{project}\n\n"
            "## 🔄 Current Status\n"
            f"{status}\n\n"
            f"## 🤖 Your (`{agent_name}`) Context\n"
            f"{agent_ctx}\n\n"
            "## ⚠️ Recent Errors\n"
            f"{recent_errors}\n"
        )

    def build_compact_context(self, agent_name: str) -> str:
        status = self.read_status() or "_(no status)_"
        agent_ctx = self.read_agent_context(agent_name) or "_(no agent context)_"
        return (
            "## 🔄 Current Status\n"
            f"{status}\n\n"
            f"## 🤖 Your (`{agent_name}`) Context\n"
            f"{agent_ctx}\n"
        )
