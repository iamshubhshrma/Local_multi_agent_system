"""
BaseAgent — shared LLM call, context injection, JSON parsing, file helpers.

Every specialist agent inherits from this class. It enforces:

- All LLM calls go through ``_call_llm`` (so context is always injected)
- All JSON parsing goes through ``_parse_json`` (handles fences / preamble)
- All filesystem access uses ``FileTools`` (so the sandbox is enforced)
- Every conversation logs to the agent's ``.context/agents/<name>.md`` file
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import requests

from core.context_manager import ContextManager
from tools.file_tools import FileTools


OLLAMA_BASE_DEFAULT = "http://localhost:11434"


class OllamaError(RuntimeError):
    """Raised when the Ollama API returns a non-OK response."""


class BaseAgent:
    """Base class for all specialist agents."""

    name: str = "base"
    model: str = "qwen2.5:3b"
    use_compact_context: bool = False

    # LLM call defaults; subclasses may override.
    DEFAULT_OPTIONS: dict[str, Any] = {
        "temperature": 0.1,
        "num_ctx": 8192,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
    }

    def __init__(
        self,
        workspace_root: str,
        ollama_base: str = OLLAMA_BASE_DEFAULT,
        verbose: bool = True,
    ) -> None:
        self.workspace_root = workspace_root
        self.fs = FileTools(workspace_root)
        self.ctx = ContextManager(workspace_root)
        self.ollama_base = ollama_base.rstrip("/")
        self.verbose = verbose
        self._conversation: list[dict[str, str]] = []

    # ------------------------------------------------------------------ #
    # LLM interface
    # ------------------------------------------------------------------ #
    def _agent_instructions(self) -> str:
        """Override per agent — short role description and output schema."""
        return "You are a helpful assistant."

    def _build_system_prompt(self) -> str:
        if self.use_compact_context:
            ctx_block = self.ctx.build_compact_context(self.name)
        else:
            ctx_block = self.ctx.build_system_context(self.name)
        return (
            f"{self._agent_instructions()}\n\n"
            "---\n"
            "# Context (provided by the system; do not echo)\n\n"
            f"{ctx_block}"
        )

    def _call_llm(
        self,
        user_prompt: str,
        *,
        reset_conversation: bool = True,
        options: dict[str, Any] | None = None,
        timeout: int = 180,
    ) -> str:
        """POST to ``/api/chat`` and return the assistant message content."""
        if reset_conversation:
            self._conversation = []
        system = self._build_system_prompt()
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        messages.extend(self._conversation)
        messages.append({"role": "user", "content": user_prompt})

        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {**self.DEFAULT_OPTIONS, **(options or {})},
        }

        if self.verbose:
            preview = user_prompt[:120].replace("\n", " ")
            print(f"[{self.name}] → {self.model} :: {preview}{'…' if len(user_prompt) > 120 else ''}")

        t0 = time.monotonic()
        try:
            r = requests.post(
                f"{self.ollama_base}/api/chat", json=body, timeout=timeout
            )
        except requests.RequestException as e:
            raise OllamaError(f"Ollama request failed: {e}") from e

        if r.status_code != 200:
            raise OllamaError(f"Ollama returned {r.status_code}: {r.text[:500]}")

        data = r.json()
        content = (data.get("message") or {}).get("content", "")
        if not content:
            raise OllamaError(f"Empty response from Ollama: {data}")

        self._conversation.append({"role": "user", "content": user_prompt})
        self._conversation.append({"role": "assistant", "content": content})

        if self.verbose:
            elapsed = time.monotonic() - t0
            preview = content[:120].replace("\n", " ")
            print(
                f"[{self.name}] ← {len(content)} chars in {elapsed:.1f}s :: "
                f"{preview}{'…' if len(content) > 120 else ''}"
            )
        return content

    # ------------------------------------------------------------------ #
    # JSON parsing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalise_llm_json(text: str) -> str:
        """Fix common LLM JSON output issues:
        1. Python triple-quoted strings → valid JSON strings
        2. Raw newlines/tabs inside JSON string values → escaped sequences
        """
        def replace_triple(m: re.Match) -> str:
            inner = m.group(1)
            inner = inner.replace('"', '\\"')
            inner = inner.replace("\n", "\\n")
            inner = inner.replace("\r", "\\r")
            inner = inner.replace("\t", "\\t")
            return f'"{inner}"'

        text = re.sub(r'"""(.*?)"""', replace_triple, text, flags=re.DOTALL)
        text = re.sub(r"'''(.*?)'''", replace_triple, text, flags=re.DOTALL)

        # Escape raw control characters inside JSON string values.
        # Models often embed actual newlines instead of \n in string values.
        result: list[str] = []
        in_string = False
        escape = False
        for ch in text:
            if escape:
                result.append(ch)
                escape = False
                continue
            if ch == "\\" and in_string:
                result.append(ch)
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                result.append(ch)
                continue
            if in_string and ch == "\n":
                result.append("\\n")
                continue
            if in_string and ch == "\r":
                result.append("\\r")
                continue
            if in_string and ch == "\t":
                result.append("\\t")
                continue
            result.append(ch)
        return "".join(result)

    @staticmethod
    def _parse_json(raw: str) -> dict | list:
        """Parse a JSON object/array from a possibly-noisy LLM response."""
        if raw is None:
            return {}
        text = raw.strip()

        # Strip ``` fences only when the text STARTS with one (outer JSON wrapper).
        # Using re.search would match fences embedded inside content strings (e.g.
        # ```bash blocks inside a README), corrupting the JSON.
        m = re.match(r"```(?:json|JSON)?\s*", text)
        if m:
            after_open = text[m.end():]
            last_fence = after_open.rfind("```")
            if last_fence != -1:
                text = after_open[:last_fence].strip()
            else:
                text = after_open.strip()

        # Convert Python triple-quoted strings to valid JSON strings.
        text = BaseAgent._normalise_llm_json(text)

        # Direct attempt.
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Find the outermost {...} or [...] block.
        for opener, closer in (("{", "}"), ("[", "]")):
            start = text.find(opener)
            if start == -1:
                continue
            depth = 0
            in_str = False
            escape = False
            for i in range(start, len(text)):
                ch = text[i]
                if escape:
                    escape = False
                    continue
                if ch == "\\":
                    escape = True
                    continue
                if ch == '"' and not escape:
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        chunk = text[start : i + 1]
                        try:
                            return json.loads(chunk)
                        except json.JSONDecodeError:
                            break
        return {}

    def _call_llm_json(
        self,
        user_prompt: str,
        required_keys: list[str] | None = None,
        max_retries: int = 2,
        options: dict[str, Any] | None = None,
        timeout: int = 180,
    ) -> dict:
        """Call the LLM and retry up to max_retries times if the response isn't
        a valid JSON dict (or is missing required_keys).  Returns {} on total failure."""
        raw = self._call_llm(user_prompt, reset_conversation=True, options=options, timeout=timeout)
        result = self._parse_json(raw)

        for attempt in range(max_retries):
            is_valid = isinstance(result, dict)
            if is_valid and required_keys:
                is_valid = all(k in result for k in required_keys)
            if is_valid:
                return result  # type: ignore[return-value]
            # Ask the model to try again with stricter framing.
            retry_prompt = (
                "Your previous response was not valid JSON or was missing required keys "
                f"({required_keys}). Reply with ONLY a JSON object — no prose, no fences."
            )
            if self.verbose:
                print(f"[{self.name}] JSON retry {attempt + 1}/{max_retries}")
            raw = self._call_llm(retry_prompt, reset_conversation=False, options=options, timeout=timeout)
            result = self._parse_json(raw)

        return result if isinstance(result, dict) else {}

    # ------------------------------------------------------------------ #
    # File helpers (thin pass-throughs for ergonomics)
    # ------------------------------------------------------------------ #
    def read(self, path: str) -> str:
        r = self.fs.read_file(path)
        return r["content"] if r.get("ok") else ""

    def write(self, path: str, content: str) -> dict:
        return self.fs.write_file(path, content)

    def patch(self, path: str, old_str: str, new_str: str) -> dict:
        return self.fs.patch_file(path, old_str, new_str)

    def exists(self, path: str) -> bool:
        return self.fs.file_exists(path)

    # ------------------------------------------------------------------ #
    # Subclass contract
    # ------------------------------------------------------------------ #
    def run(self, *args: Any, **kwargs: Any) -> dict:  # pragma: no cover
        raise NotImplementedError("Subclasses must implement run().")
