"""Unit tests for tools, schema validation, AST math safety, and path sandboxing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent.memory import MemoryStore
from agent.tools import build_default_registry, resolve_sandbox_path, safe_calculate


class TestTools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "workspace"
        self.workspace.mkdir()
        (self.workspace / "guide.md").write_text(
            "# Agent Guide\n\nHuman approval protects risky actions like delete_file.\n",
            encoding="utf-8",
        )
        self.memory = MemoryStore(storage_path=Path(self.tmp.name) / "memory.json")
        self.registry = build_default_registry(self.workspace, self.memory)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_safe_calculate_valid_expressions(self) -> None:
        self.assertEqual(safe_calculate("(12 + 8) * 3"), 60)
        self.assertEqual(safe_calculate("-5 + 2.5"), -2.5)
        self.assertEqual(safe_calculate("2 ** 10"), 1024)

    def test_safe_calculate_blocks_code_execution_and_huge_exponents(self) -> None:
        with self.assertRaises(ValueError):
            safe_calculate("__import__('os').system('echo hacked')")
        with self.assertRaises(ValueError):
            safe_calculate("9 ** 999999")
        with self.assertRaises(ValueError):
            safe_calculate("True + 1")

    def test_sandbox_blocks_traversal_and_absolute_paths(self) -> None:
        with self.assertRaises(ValueError):
            resolve_sandbox_path(self.workspace, "../secret.txt")
        with self.assertRaises(ValueError):
            resolve_sandbox_path(self.workspace, str(self.workspace.resolve() / "guide.md"))
        ok = resolve_sandbox_path(self.workspace, "sub/file.txt")
        self.assertTrue(ok.is_relative_to(self.workspace.resolve()))

    def test_list_read_and_search_notes(self) -> None:
        out, err = self.registry.execute("list_files", {})
        self.assertFalse(err)
        self.assertIn("guide.md", out)

        out, err = self.registry.execute("read_file", {"path": "guide.md"})
        self.assertFalse(err)
        self.assertIn("Human approval", out)

        out, err = self.registry.execute("search_notes", {"query": "approval risky"})
        self.assertFalse(err)
        self.assertIn("guide.md", out)

    def test_write_and_delete_file(self) -> None:
        out, err = self.registry.execute(
            "write_file",
            {"path": "notes/hello.txt", "content": "hello world"},
        )
        self.assertFalse(err)
        self.assertIn("Wrote 11", out)
        self.assertTrue((self.workspace / "notes" / "hello.txt").exists())

        out, err = self.registry.execute("delete_file", {"path": "notes/hello.txt"})
        self.assertFalse(err)
        self.assertFalse((self.workspace / "notes" / "hello.txt").exists())

    def test_schema_validation_catches_bad_arguments(self) -> None:
        out, err = self.registry.execute("read_file", {})
        self.assertTrue(err)
        self.assertIn("Missing required argument", out)

        out, err = self.registry.execute("calculate", {"expression": 123})
        self.assertTrue(err)
        self.assertIn("must be type 'string'", out)

        out, err = self.registry.execute("read_file", {"path": "guide.md", "extra": "nope"})
        self.assertTrue(err)
        self.assertIn("Unexpected argument", out)

        out, err = self.registry.execute("nonexistent_tool", {})
        self.assertTrue(err)
        self.assertIn("unknown tool", out)


if __name__ == "__main__":
    unittest.main()
