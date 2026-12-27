"""Short-term conversation history and persistent JSON notes memory."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.types import Message


class MemoryStore:
    """Stores conversation messages and durable notes with context trimming."""

    def __init__(
        self,
        storage_path: str | Path | None = None,
        max_messages: int = 24,
    ) -> None:
        self.storage_path = Path(storage_path) if storage_path else None
        self.max_messages = max_messages
        self.messages: list[Message] = []
        self.notes: list[dict[str, str]] = []
        if self.storage_path and self.storage_path.exists():
            self.load()

    def add_message(self, message: Message) -> None:
        self.messages.append(message)
        self._trim()

    def get_context(self, system_prompt: str) -> list[Message]:
        """Return system prompt + bounded recent history."""
        return [Message(role="system", content=system_prompt), *self.messages]

    def save_note(self, title: str, content: str) -> dict[str, str]:
        note = {
            "title": title.strip(),
            "content": content.strip(),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        self.notes.append(note)
        self.save()
        return note

    def search_notes(self, query: str) -> list[dict[str, str]]:
        terms = [t for t in query.lower().split() if t]
        if not terms:
            return list(self.notes)
        matches: list[dict[str, str]] = []
        for note in self.notes:
            haystack = f"{note['title']} {note['content']}".lower()
            if any(term in haystack for term in terms):
                matches.append(note)
        return matches

    def clear_history(self) -> None:
        self.messages.clear()
        self.save()

    def save(self) -> None:
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "messages": [m.to_dict() for m in self.messages],
            "notes": self.notes,
        }
        self.storage_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self) -> None:
        if self.storage_path is None or not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self.messages = [Message.from_dict(item) for item in raw.get("messages", [])]
        self.notes = list(raw.get("notes", []))
        self._trim()

    def _trim(self) -> None:
        if len(self.messages) <= self.max_messages:
            return
        trimmed = self.messages[-self.max_messages :]
        # Avoid starting the context window with orphaned tool output messages.
        while trimmed and trimmed[0].role == "tool":
            trimmed.pop(0)
        self.messages = trimmed
