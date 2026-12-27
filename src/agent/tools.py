"""Tool definitions, JSON Schema validation, safe execution, and RAG search."""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent.memory import MemoryStore

_ALLOWED_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> float | int:
    """Safely evaluate basic arithmetic without Python eval()."""
    if len(expression) > 200:
        raise ValueError("Expression too long (max 200 characters).")
    tree = ast.parse(expression, mode="eval")

    def _eval(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("Booleans are not allowed in calculations.")
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
            return _ALLOWED_UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large (max magnitude 1000).")
            return _ALLOWED_BINARY_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")

    result = _eval(tree)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


def resolve_sandbox_path(workspace: Path, relative_path: str) -> Path:
    """Resolve a path and guarantee it remains inside the workspace root."""
    if not relative_path or "\x00" in relative_path:
        raise ValueError("Invalid file path.")
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ValueError("Absolute paths are blocked; use a path relative to the workspace.")
    root = workspace.resolve()
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Path traversal outside workspace is blocked.")
    return resolved


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    requires_approval: bool = False
    risk_summary: str = "Modifies state"

    def to_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


def _check_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


class ToolRegistry:
    """Holds registered tools, exports schemas, validates arguments, and runs calls."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [spec.to_schema() for spec in self._tools.values()]

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def validate_args(self, spec: ToolSpec, arguments: dict[str, Any]) -> str | None:
        if not isinstance(arguments, dict):
            return "Arguments must be a JSON object."
        required = spec.parameters.get("required", [])
        properties = spec.parameters.get("properties", {})
        for key in required:
            if key not in arguments:
                return f"Missing required argument '{key}' for tool '{spec.name}'."
        for key, value in arguments.items():
            if key not in properties:
                return f"Unexpected argument '{key}' for tool '{spec.name}'."
            expected_type = properties[key].get("type")
            if expected_type and not _check_type(value, expected_type):
                return (
                    f"Argument '{key}' for tool '{spec.name}' must be type "
                    f"'{expected_type}', got '{type(value).__name__}'."
                )
        return None

    def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Execute a tool safely, returning (output_text, is_error)."""
        spec = self.get(name)
        if spec is None:
            return f"Error: unknown tool '{name}'. Available tools: {', '.join(self.list_names())}", True
        error = self.validate_args(spec, arguments)
        if error is not None:
            return f"Error: {error}", True
        try:
            output = spec.handler(**arguments)
            return str(output), False
        except Exception as exc:  # noqa: BLE001 — return clean error text to LLM
            return f"Error executing '{name}': {exc}", True


def build_default_registry(workspace: str | Path, memory: MemoryStore) -> ToolRegistry:
    """Create the default toolset with read-only and approval-gated tools."""
    workspace_path = Path(workspace).resolve()
    workspace_path.mkdir(parents=True, exist_ok=True)
    registry = ToolRegistry()

    def calculate(expression: str) -> str:
        result = safe_calculate(expression)
        return f"{expression} = {result}"

    def list_files(subdir: str = ".") -> str:
        target = resolve_sandbox_path(workspace_path, subdir)
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Directory not found: {subdir}")
        items: list[str] = []
        for entry in sorted(target.rglob("*")):
            if entry.is_file():
                items.append(str(entry.relative_to(workspace_path)).replace("\\", "/"))
        return "\n".join(items) if items else "(workspace is empty)"

    def read_file(path: str) -> str:
        target = resolve_sandbox_path(workspace_path, path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        text = target.read_text(encoding="utf-8")
        if len(text) > 8000:
            return text[:8000] + "\n... (truncated)"
        return text

    def search_notes(query: str) -> str:
        terms = [t for t in re.findall(r"[a-zA-Z0-9_]+", query.lower()) if len(t) > 1]
        if not terms:
            raise ValueError("Provide at least one search keyword.")
        hits: list[tuple[int, str, str]] = []

        # Search saved memory notes
        for note in memory.notes:
            text = f"{note['title']}: {note['content']}"
            score = sum(text.lower().count(term) for term in terms)
            if score > 0:
                hits.append((score, f"memory:{note['title']}", text[:240]))

        # Search workspace markdown/text documents (lightweight RAG)
        for doc in sorted(workspace_path.rglob("*")):
            if not doc.is_file() or doc.suffix.lower() not in {".md", ".txt"}:
                continue
            rel = str(doc.relative_to(workspace_path)).replace("\\", "/")
            for chunk in doc.read_text(encoding="utf-8").split("\n\n"):
                cleaned = " ".join(chunk.split())
                if not cleaned:
                    continue
                score = sum(cleaned.lower().count(term) for term in terms)
                if score > 0:
                    hits.append((score, rel, cleaned[:280]))

        if not hits:
            return f"No matches found for '{query}'."
        hits.sort(key=lambda item: item[0], reverse=True)
        lines = [f"[{source}] (score={score}) {snippet}" for score, source, snippet in hits[:5]]
        return "\n".join(lines)

    def save_note(title: str, content: str) -> str:
        note = memory.save_note(title=title, content=content)
        return f"Saved note '{note['title']}' at {note['saved_at']}."

    def write_file(path: str, content: str) -> str:
        target = resolve_sandbox_path(workspace_path, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to '{path}'."

    def delete_file(path: str) -> str:
        target = resolve_sandbox_path(workspace_path, path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        target.unlink()
        return f"Deleted '{path}'."

    registry.register(
        ToolSpec(
            name="calculate",
            description="Safely evaluate an arithmetic math expression.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression, e.g. '(12 + 8) * 3'."}
                },
                "required": ["expression"],
            },
            handler=calculate,
            requires_approval=False,
            risk_summary="Read-only math calculation",
        )
    )
    registry.register(
        ToolSpec(
            name="list_files",
            description="List files inside the sandboxed workspace directory.",
            parameters={
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Relative subdirectory to list (default '.')."}
                },
                "required": [],
            },
            handler=list_files,
            requires_approval=False,
            risk_summary="Read-only directory listing",
        )
    )
    registry.register(
        ToolSpec(
            name="read_file",
            description="Read a UTF-8 text file inside the sandboxed workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path within the workspace."}
                },
                "required": ["path"],
            },
            handler=read_file,
            requires_approval=False,
            risk_summary="Read-only file access",
        )
    )
    registry.register(
        ToolSpec(
            name="search_notes",
            description="Search workspace markdown/text docs and saved memory notes (simple RAG).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords to search for."}
                },
                "required": ["query"],
            },
            handler=search_notes,
            requires_approval=False,
            risk_summary="Read-only knowledge search",
        )
    )
    registry.register(
        ToolSpec(
            name="save_note",
            description="Save a persistent note to agent memory. Requires human approval.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short title for the note."},
                    "content": {"type": "string", "description": "Note body text."},
                },
                "required": ["title", "content"],
            },
            handler=save_note,
            requires_approval=True,
            risk_summary="Persists a new note into agent memory",
        )
    )
    registry.register(
        ToolSpec(
            name="write_file",
            description="Create or overwrite a file in the sandboxed workspace. Requires human approval.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path within the workspace."},
                    "content": {"type": "string", "description": "Text content to write."},
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            requires_approval=True,
            risk_summary="Creates or overwrites a workspace file",
        )
    )
    registry.register(
        ToolSpec(
            name="delete_file",
            description="Delete a file in the sandboxed workspace. Requires human approval.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path within the workspace."},
                },
                "required": ["path"],
            },
            handler=delete_file,
            requires_approval=True,
            risk_summary="Permanently deletes a workspace file",
        )
    )
    return registry
