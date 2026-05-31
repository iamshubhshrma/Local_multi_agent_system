"""
FileTools — sandboxed filesystem operations.

All agents access the filesystem exclusively through this class. Paths are
resolved relative to ``workspace_root`` and any path that escapes the workspace
raises ``PermissionError`` (caught and returned as ``{"ok": False, ...}``).
"""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


class FileTools:
    """Sandboxed filesystem operations anchored to a workspace root."""

    def __init__(self, workspace_root: str | os.PathLike[str]) -> None:
        self.root = Path(workspace_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Path security
    # ------------------------------------------------------------------ #
    def _resolve(self, path: str | os.PathLike[str]) -> Path:
        """Resolve a path under the workspace root, refusing escapes."""
        candidate = (self.root / str(path)).resolve()
        # Use os.path.commonpath for cross-platform correctness.
        try:
            common = Path(os.path.commonpath([str(candidate), str(self.root)]))
        except ValueError:
            # Different drives on Windows
            raise PermissionError(f"Path escapes workspace: {path}")
        if common != self.root:
            raise PermissionError(f"Path escapes workspace: {path}")
        return candidate

    @staticmethod
    def _ok(**fields: Any) -> dict:
        return {"ok": True, **fields}

    @staticmethod
    def _err(message: str, **fields: Any) -> dict:
        return {"ok": False, "error": message, **fields}

    # ------------------------------------------------------------------ #
    # Read operations
    # ------------------------------------------------------------------ #
    def read_file(self, path: str) -> dict:
        try:
            p = self._resolve(path)
            if not p.exists():
                return self._err(f"File not found: {path}")
            if not p.is_file():
                return self._err(f"Not a file: {path}")
            content = p.read_text(encoding="utf-8", errors="replace")
            stat = p.stat()
            return self._ok(
                path=str(p.relative_to(self.root)).replace(os.sep, "/"),
                content=content,
                lines=content.count("\n") + (0 if content.endswith("\n") else 1),
                size=stat.st_size,
                modified=datetime.fromtimestamp(stat.st_mtime).isoformat(),
            )
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def read_lines(self, path: str, start: int, end: int) -> dict:
        """Read lines [start, end] inclusive, 1-indexed."""
        try:
            p = self._resolve(path)
            if not p.exists():
                return self._err(f"File not found: {path}")
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            start_i = max(1, int(start))
            end_i = min(len(lines), int(end))
            if start_i > end_i:
                return self._err("start > end after clamping")
            chunk = "\n".join(lines[start_i - 1 : end_i])
            return self._ok(
                path=path,
                start=start_i,
                end=end_i,
                content=chunk,
                total_lines=len(lines),
            )
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def grep_file(self, path: str, pattern: str) -> dict:
        try:
            p = self._resolve(path)
            if not p.exists():
                return self._err(f"File not found: {path}")
            regex = re.compile(pattern)
            matches: list[dict] = []
            for i, line in enumerate(
                p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
            ):
                if regex.search(line):
                    matches.append({"line": i, "text": line})
            return self._ok(path=path, pattern=pattern, matches=matches, count=len(matches))
        except re.error as e:
            return self._err(f"Invalid regex: {e}")
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def search_in_files(self, pattern: str, path: str = ".", glob: str = "**/*") -> dict:
        """Regex search across files matching ``glob`` under ``path``."""
        try:
            root = self._resolve(path)
            if not root.exists():
                return self._err(f"Path not found: {path}")
            regex = re.compile(pattern)
            results: list[dict] = []
            for f in root.glob(glob):
                if not f.is_file():
                    continue
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                file_matches: list[dict] = []
                for i, line in enumerate(text.splitlines(), start=1):
                    if regex.search(line):
                        file_matches.append({"line": i, "text": line})
                if file_matches:
                    results.append(
                        {
                            "path": str(f.relative_to(self.root)).replace(os.sep, "/"),
                            "matches": file_matches,
                        }
                    )
            return self._ok(
                pattern=pattern,
                root=path,
                files=results,
                file_count=len(results),
                match_count=sum(len(r["matches"]) for r in results),
            )
        except re.error as e:
            return self._err(f"Invalid regex: {e}")
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    # ------------------------------------------------------------------ #
    # Write operations
    # ------------------------------------------------------------------ #
    def write_file(self, path: str, content: str, overwrite: bool = True) -> dict:
        try:
            p = self._resolve(path)
            if p.exists() and not overwrite:
                return self._err(f"File exists and overwrite=False: {path}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return self._ok(
                path=path,
                bytes_written=len(content.encode("utf-8")),
                lines=content.count("\n") + (0 if content.endswith("\n") else 1),
            )
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def append_file(self, path: str, content: str) -> dict:
        try:
            p = self._resolve(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(content)
            return self._ok(path=path, bytes_appended=len(content.encode("utf-8")))
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def create_directory(self, path: str) -> dict:
        try:
            p = self._resolve(path)
            p.mkdir(parents=True, exist_ok=True)
            return self._ok(path=path, created=True)
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def patch_file(self, path: str, old_str: str, new_str: str) -> dict:
        """Replace the first exact occurrence of ``old_str`` with ``new_str``."""
        try:
            p = self._resolve(path)
            if not p.exists():
                return self._err(f"File not found: {path}")
            original = p.read_text(encoding="utf-8", errors="replace")
            if old_str not in original:
                return self._err("old_str not found in file", path=path)
            occurrences = original.count(old_str)
            patched = original.replace(old_str, new_str, 1)
            p.write_text(patched, encoding="utf-8")
            diff = "\n".join(
                difflib.unified_diff(
                    original.splitlines(),
                    patched.splitlines(),
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                    lineterm="",
                )
            )
            return self._ok(
                path=path,
                occurrences_found=occurrences,
                occurrences_replaced=1,
                diff=diff,
            )
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def insert_after_line(self, path: str, line_number: int, content: str) -> dict:
        try:
            p = self._resolve(path)
            if not p.exists():
                return self._err(f"File not found: {path}")
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            idx = max(0, min(int(line_number), len(lines)))
            insertion = content.splitlines() or [content]
            new_lines = lines[:idx] + insertion + lines[idx:]
            text = "\n".join(new_lines)
            if not text.endswith("\n"):
                text += "\n"
            p.write_text(text, encoding="utf-8")
            return self._ok(path=path, inserted_after=idx, lines_added=len(insertion))
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def delete_file(self, path: str) -> dict:
        try:
            p = self._resolve(path)
            if not p.exists():
                return self._err(f"File not found: {path}")
            if p.is_dir():
                shutil.rmtree(p)
                return self._ok(path=path, deleted=True, type="directory")
            p.unlink()
            return self._ok(path=path, deleted=True, type="file")
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def move_file(self, src: str, dst: str) -> dict:
        try:
            s = self._resolve(src)
            d = self._resolve(dst)
            if not s.exists():
                return self._err(f"Source not found: {src}")
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d))
            return self._ok(src=src, dst=dst, moved=True)
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def copy_file(self, src: str, dst: str) -> dict:
        try:
            s = self._resolve(src)
            d = self._resolve(dst)
            if not s.exists():
                return self._err(f"Source not found: {src}")
            d.parent.mkdir(parents=True, exist_ok=True)
            if s.is_dir():
                shutil.copytree(str(s), str(d), dirs_exist_ok=True)
            else:
                shutil.copy2(str(s), str(d))
            return self._ok(src=src, dst=dst, copied=True)
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    # ------------------------------------------------------------------ #
    # Inspection
    # ------------------------------------------------------------------ #
    def list_directory(self, path: str = ".", recursive: bool = False) -> dict:
        try:
            p = self._resolve(path)
            if not p.exists():
                return self._err(f"Path not found: {path}")
            entries: list[dict] = []
            iterator = p.rglob("*") if recursive else p.iterdir()
            for child in iterator:
                try:
                    rel = str(child.relative_to(self.root)).replace(os.sep, "/")
                except ValueError:
                    continue
                entries.append(
                    {
                        "path": rel,
                        "name": child.name,
                        "type": "dir" if child.is_dir() else "file",
                        "size": child.stat().st_size if child.is_file() else 0,
                    }
                )
            entries.sort(key=lambda e: (e["type"] != "dir", e["path"]))
            return self._ok(path=path, entries=entries, count=len(entries))
        except Exception as e:  # noqa: BLE001
            return self._err(str(e))

    def file_exists(self, path: str) -> bool:
        try:
            return self._resolve(path).exists()
        except Exception:  # noqa: BLE001
            return False

    def get_tree(self, path: str = ".", max_depth: int = 4) -> str:
        """Return an ASCII tree of the workspace, ignoring common cruft."""
        try:
            root = self._resolve(path)
        except Exception:  # noqa: BLE001
            return ""
        if not root.exists():
            return ""

        IGNORE = {
            "__pycache__",
            ".git",
            ".venv",
            "venv",
            "node_modules",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "dist",
            "build",
            ".context/snapshots",  # noisy
        }

        lines: list[str] = [root.name + "/"]

        def walk(directory: Path, prefix: str, depth: int) -> None:
            if depth > max_depth:
                return
            try:
                children = sorted(
                    [
                        c
                        for c in directory.iterdir()
                        if c.name not in IGNORE and not any(
                            fnmatch.fnmatch(c.name, pat) for pat in ("*.pyc",)
                        )
                    ],
                    key=lambda c: (c.is_file(), c.name.lower()),
                )
            except PermissionError:
                return
            for i, child in enumerate(children):
                connector = "└── " if i == len(children) - 1 else "├── "
                lines.append(f"{prefix}{connector}{child.name}{'/' if child.is_dir() else ''}")
                if child.is_dir():
                    extension = "    " if i == len(children) - 1 else "│   "
                    walk(child, prefix + extension, depth + 1)

        walk(root, "", 1)
        return "\n".join(lines)
