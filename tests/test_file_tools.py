"""Tests for tools/file_tools.py — FileTools sandboxed filesystem API."""
import os
import pytest
from tools.file_tools import FileTools


@pytest.fixture
def ft(tmp_path):
    return FileTools(str(tmp_path))


# ------------------------------------------------------------------ #
# Path sandbox
# ------------------------------------------------------------------ #
class TestPathSandbox:
    def test_normal_path_allowed(self, ft, tmp_path):
        r = ft.write_file("hello.txt", "hi")
        assert r["ok"]

    def test_traversal_blocked(self, ft):
        with pytest.raises(PermissionError):
            ft._resolve("../../etc/passwd")

    def test_absolute_outside_blocked(self, ft):
        with pytest.raises(PermissionError):
            ft._resolve("/etc/passwd")


# ------------------------------------------------------------------ #
# write_file / read_file
# ------------------------------------------------------------------ #
class TestReadWrite:
    def test_round_trip(self, ft):
        ft.write_file("a/b/c.txt", "hello")
        r = ft.read_file("a/b/c.txt")
        assert r["ok"]
        assert r["content"] == "hello"

    def test_overwrite_false(self, ft):
        ft.write_file("x.txt", "first")
        r = ft.write_file("x.txt", "second", overwrite=False)
        assert not r["ok"]
        assert "overwrite" in r["error"].lower()

    def test_read_missing(self, ft):
        r = ft.read_file("nope.txt")
        assert not r["ok"]
        assert "not found" in r["error"].lower()

    def test_read_lines_range(self, ft):
        ft.write_file("lines.txt", "a\nb\nc\nd\ne")
        r = ft.read_lines("lines.txt", 2, 4)
        assert r["ok"]
        assert r["content"] == "b\nc\nd"

    def test_lines_metadata(self, ft):
        ft.write_file("meta.txt", "line1\nline2\nline3")
        r = ft.read_file("meta.txt")
        assert r["lines"] == 3


# ------------------------------------------------------------------ #
# append_file
# ------------------------------------------------------------------ #
class TestAppend:
    def test_append_creates(self, ft):
        r = ft.append_file("log.txt", "first\n")
        assert r["ok"]
        assert ft.read_file("log.txt")["content"] == "first\n"

    def test_append_accumulates(self, ft):
        ft.append_file("log.txt", "a\n")
        ft.append_file("log.txt", "b\n")
        assert ft.read_file("log.txt")["content"] == "a\nb\n"


# ------------------------------------------------------------------ #
# patch_file
# ------------------------------------------------------------------ #
class TestPatch:
    def test_patch_replaces_first(self, ft):
        ft.write_file("p.py", "foo = 1\nfoo = 2\n")
        r = ft.patch_file("p.py", "foo = 1", "bar = 1")
        assert r["ok"]
        assert r["occurrences_replaced"] == 1
        content = ft.read_file("p.py")["content"]
        assert "bar = 1" in content
        assert "foo = 2" in content  # second occurrence untouched

    def test_patch_missing_old_str(self, ft):
        ft.write_file("q.py", "hello")
        r = ft.patch_file("q.py", "NOTHERE", "x")
        assert not r["ok"]

    def test_patch_missing_file(self, ft):
        r = ft.patch_file("ghost.py", "x", "y")
        assert not r["ok"]

    def test_patch_diff_returned(self, ft):
        ft.write_file("d.py", "x = 1\n")
        r = ft.patch_file("d.py", "x = 1", "x = 2")
        assert r["ok"]
        assert "diff" in r
        assert "x = 2" in r["diff"]


# ------------------------------------------------------------------ #
# create_directory / file_exists / delete_file
# ------------------------------------------------------------------ #
class TestDirOps:
    def test_create_nested(self, ft):
        r = ft.create_directory("a/b/c")
        assert r["ok"]
        assert (ft.root / "a/b/c").is_dir()

    def test_file_exists(self, ft):
        assert not ft.file_exists("x.txt")
        ft.write_file("x.txt", "")
        assert ft.file_exists("x.txt")

    def test_delete_file(self, ft):
        ft.write_file("del.txt", "bye")
        r = ft.delete_file("del.txt")
        assert r["ok"]
        assert not ft.file_exists("del.txt")

    def test_delete_missing(self, ft):
        r = ft.delete_file("ghost.txt")
        assert not r["ok"]


# ------------------------------------------------------------------ #
# move_file / copy_file
# ------------------------------------------------------------------ #
class TestMoveCopy:
    def test_move(self, ft):
        ft.write_file("src.txt", "data")
        ft.move_file("src.txt", "dst.txt")
        assert not ft.file_exists("src.txt")
        assert ft.read_file("dst.txt")["content"] == "data"

    def test_copy(self, ft):
        ft.write_file("orig.txt", "orig")
        ft.copy_file("orig.txt", "copy.txt")
        assert ft.file_exists("orig.txt")
        assert ft.read_file("copy.txt")["content"] == "orig"


# ------------------------------------------------------------------ #
# insert_after_line
# ------------------------------------------------------------------ #
class TestInsert:
    def test_insert_after_line_1(self, ft):
        ft.write_file("ins.txt", "line1\nline2\nline3")
        r = ft.insert_after_line("ins.txt", 1, "inserted")
        assert r["ok"]
        lines = ft.read_file("ins.txt")["content"].splitlines()
        assert lines[1] == "inserted"
        assert lines[0] == "line1"


# ------------------------------------------------------------------ #
# list_directory / get_tree
# ------------------------------------------------------------------ #
class TestInspection:
    def test_list_directory(self, ft):
        ft.write_file("a.txt", "")
        ft.write_file("b.txt", "")
        ft.create_directory("subdir")
        r = ft.list_directory(".")
        assert r["ok"]
        names = {e["name"] for e in r["entries"]}
        assert {"a.txt", "b.txt", "subdir"}.issubset(names)

    def test_list_recursive(self, ft):
        ft.write_file("sub/deep.txt", "")
        r = ft.list_directory(".", recursive=True)
        paths = {e["path"] for e in r["entries"]}
        assert "sub/deep.txt" in paths

    def test_get_tree(self, ft):
        ft.write_file("main.py", "")
        ft.create_directory("src")
        ft.write_file("src/app.py", "")
        tree = ft.get_tree()
        assert "main.py" in tree
        assert "src" in tree


# ------------------------------------------------------------------ #
# grep_file / search_in_files
# ------------------------------------------------------------------ #
class TestSearch:
    def test_grep_file(self, ft):
        ft.write_file("code.py", "import os\nimport sys\n")
        r = ft.grep_file("code.py", r"import \w+")
        assert r["ok"]
        assert r["count"] == 2

    def test_search_in_files(self, ft):
        ft.write_file("a.py", "def foo():\n    pass\n")
        ft.write_file("b.py", "def bar():\n    pass\n")
        r = ft.search_in_files(r"def \w+", glob="**/*.py")
        assert r["ok"]
        assert r["file_count"] == 2
        assert r["match_count"] == 2
