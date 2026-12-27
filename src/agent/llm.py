"""Thin LLM provider adapters: Mock (offline), Ollama (local), and Gemini."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any, Protocol

from agent.types import LLMResponse, Message, ToolCall


class LLMProvider(Protocol):
    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        provider_state: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


class MockLLM:
    """Deterministic offline LLM for learning, demos, and automated testing."""

    def __init__(self) -> None:
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"call_{self._counter}"

    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        provider_state: dict[str, Any] | None = None,
    ) -> LLMResponse:
        # Find the most recent user message and any tool results after it.
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role == "user":
                last_user_idx = idx
                break
        user_text = messages[last_user_idx].content if last_user_idx >= 0 else ""
        lower = user_text.lower().strip()
        turn_tools = [m for m in messages[last_user_idx + 1 :] if m.role == "tool"]

        # If a tool already ran in this turn, summarize its outcome cleanly.
        if turn_tools:
            last_tool = turn_tools[-1]
            if last_tool.content.startswith("Error"):
                return LLMResponse(
                    text=(
                        f"I tried `{last_tool.tool_name}`, but it returned an error: {last_tool.content}"
                    )
                )
            if last_tool.content.startswith("Action denied by approval gate"):
                return LLMResponse(
                    text=(
                        f"Understood — I did NOT run `{last_tool.tool_name}` because approval was denied. "
                        f"Details: {last_tool.content}"
                    )
                )
            return LLMResponse(
                text=f"Done using `{last_tool.tool_name}`:\n{last_tool.content}"
            )

        # Route user intent to appropriate tool calls.
        if "delete " in lower:
            match = re.search(r"delete\s+(?:file\s+)?([^\s]+)", user_text, re.IGNORECASE)
            path = match.group(1).strip("'\"") if match else "temp.txt"
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="delete_file", arguments={"path": path})]
            )

        if "write " in lower or "create file" in lower:
            match = re.search(
                r"(?:write|create\s+file)\s+([^\s:]+)\s*(?::|with)?\s*(.*)",
                user_text,
                re.IGNORECASE,
            )
            path = match.group(1).strip("'\"") if match else "hello.txt"
            content = (match.group(2).strip() if match else "") or "Hello from my-ai-agent!"
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="write_file",
                        arguments={"path": path, "content": content},
                    )
                ]
            )

        if "save note" in lower or "remember:" in lower:
            match = re.search(
                r"(?:save note|remember)\s*:?\s*([^:|]+?)(?:\s*[|:]\s*(.+))?$",
                user_text,
                re.IGNORECASE,
            )
            title = (match.group(1).strip() if match else "Study Note") or "Study Note"
            body = (match.group(2).strip() if match and match.group(2) else title)
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="save_note",
                        arguments={"title": title, "content": body},
                    )
                ]
            )

        if "list files" in lower or "ls" == lower:
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="list_files", arguments={})]
            )

        if "read " in lower:
            match = re.search(r"read\s+(?:file\s+)?([^\s]+)", user_text, re.IGNORECASE)
            path = match.group(1).strip("'\"") if match else "agentic_notes.md"
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="read_file", arguments={"path": path})]
            )

        if "search " in lower or "find " in lower or "rag" in lower or "approval" in lower:
            cleaned = re.sub(r"^(search|find)\s+(notes?\s+for\s+)?", "", user_text, flags=re.IGNORECASE)
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="search_notes",
                        arguments={"query": cleaned.strip() or "agentic"},
                    )
                ]
            )

        math_match = re.search(r"(\(?-?\d+(?:\.\d+)?\s*[+\-*/%]\s*[\d\s+\-*/%().]+\)?)", user_text)
        if math_match or "calc" in lower:
            expr = math_match.group(1).strip() if math_match else "2 + 2"
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="calculate",
                        arguments={"expression": expr},
                    )
                ]
            )

        return LLMResponse(
            text=(
                "I'm running in MockLLM mode. Try asking me to:\n"
                "- calculate (12 + 8) * 3\n"
                "- list files\n"
                "- read agentic_notes.md\n"
                "- search approval\n"
                "- save note Topic: Short summary\n"
                "- write sandbox_test.txt: Hello world\n"
                "- delete sandbox_test.txt"
            )
        )


class OllamaLLM:
    """Local Ollama provider using only Python's standard library."""

    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434") -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        provider_state: dict[str, Any] | None = None,
    ) -> LLMResponse:
        ollama_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                ollama_messages.append(
                    {"role": "tool", "content": msg.content, "name": msg.tool_name or ""}
                )
            elif msg.tool_calls:
                ollama_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content,
                        "tool_calls": [
                            {
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            else:
                ollama_messages.append({"role": msg.role, "content": msg.content})

        ollama_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tools
        ]
        payload = {
            "model": self.model,
            "messages": ollama_messages,
            "tools": ollama_tools,
            "stream": False,
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        assistant = data.get("message", {})
        calls: list[ToolCall] = []
        for idx, raw_call in enumerate(assistant.get("tool_calls") or [], start=1):
            fn = raw_call.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(ToolCall(id=f"ollama_{idx}", name=fn.get("name", ""), arguments=args))
        return LLMResponse(text=assistant.get("content", ""), tool_calls=calls)


class GeminiLLM:
    """Gemini API provider using the modern google-genai Interactions API."""

    def __init__(self, model: str = "gemini-helium", api_key: str | None = None) -> None:
        try:
            from google import genai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "google-genai is not installed. Run: pip install -e '.[gemini]'"
            ) from exc
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=resolved_key) if resolved_key else genai.Client()
        self.model = model

    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        provider_state: dict[str, Any] | None = None,
    ) -> LLMResponse:
        state = dict(provider_state or {})
        system_instruction = next((m.content for m in messages if m.role == "system"), None)
        previous_id = state.get("previous_interaction_id")

        # Send either pending function_result steps or the latest user message.
        pending_tools: list[dict[str, Any]] = []
        if previous_id:
            for msg in reversed(messages):
                if msg.role == "tool":
                    pending_tools.append(
                        {
                            "type": "function_result",
                            "call_id": msg.tool_call_id,
                            "name": msg.tool_name,
                            "result": msg.content,
                        }
                    )
                else:
                    break
            pending_tools.reverse()

        model_input: Any
        if pending_tools:
            model_input = pending_tools
        else:
            last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
            model_input = last_user

        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": model_input,
            "tools": tools,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if previous_id:
            kwargs["previous_interaction_id"] = previous_id

        interaction = self.client.interactions.create(**kwargs)
        state["previous_interaction_id"] = interaction.id

        tool_calls: list[ToolCall] = []
        for step in getattr(interaction, "steps", []) or []:
            if getattr(step, "type", None) == "function_call":
                tool_calls.append(
                    ToolCall(
                        id=step.id,
                        name=step.name,
                        arguments=dict(step.arguments or {}),
                    )
                )

        return LLMResponse(
            text=getattr(interaction, "output_text", None) or "",
            tool_calls=tool_calls,
            provider_state=state,
        )


def build_llm(provider: str | None = None) -> LLMProvider:
    """Instantiate an LLM provider from explicit name or environment variables."""
    chosen = (provider or os.getenv("AGENT_PROVIDER") or "mock").strip().lower()
    if chosen == "mock":
        return MockLLM()
    if chosen == "ollama":
        return OllamaLLM(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    if chosen == "gemini":
        return GeminiLLM(model=os.getenv("GEMINI_MODEL", "gemini-helium"))
    raise ValueError(f"Unknown AGENT_PROVIDER '{chosen}'. Use 'mock', 'ollama', or 'gemini'.")
