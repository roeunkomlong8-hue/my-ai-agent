"""Unit tests for approval gate, audit logs, memory trimming, and agent loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.approval import ApprovalPolicy
from agent.llm import MockLLM
from agent.loop import Agent
from agent.memory import MemoryStore
from agent.tools import build_default_registry
from agent.types import ApprovalDecision, LLMResponse, Message, ToolCall


class InfiniteLoopLLM:
    """Always requests a tool call to verify max_steps protection."""

    def __init__(self) -> None:
        self.count = 0

    def generate(self, messages, tools, provider_state=None) -> LLMResponse:
        self.count += 1
        return LLMResponse(
            tool_calls=[
                ToolCall(
                    id=f"loop_{self.count}",
                    name="calculate",
                    arguments={"expression": "1 + 1"},
                )
            ]
        )


class BadToolLLM:
    """Calls an unknown tool on step 1, then gracefully reports the error on step 2."""

    def generate(self, messages, tools, provider_state=None) -> LLMResponse:
        if messages[-1].role == "tool":
            return LLMResponse(text=f"Recovered from tool message: {messages[-1].content}")
        return LLMResponse(
            tool_calls=[ToolCall(id="bad_1", name="fly_to_mars", arguments={})]
        )


class TestApprovalAndLoop(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.audit_log = self.root / "audit.jsonl"
        self.memory_path = self.root / "memory.json"
        self.memory = MemoryStore(storage_path=self.memory_path, max_messages=6)
        self.registry = build_default_registry(self.workspace, self.memory)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_read_only_tool_runs_without_prompting_approval(self) -> None:
        policy = ApprovalPolicy(mode="deny_all", audit_log_path=self.audit_log)
        agent = Agent(llm=MockLLM(), registry=self.registry, memory=self.memory, approval=policy)
        result = agent.run("calculate (10 + 5) * 2")
        self.assertEqual(result.status, "completed")
        self.assertIn("30", result.final_text)
        self.assertEqual(len(policy.history), 0)

    def test_risky_tool_blocked_when_denied_and_logged(self) -> None:
        target = self.workspace / "keep.txt"
        target.write_text("important", encoding="utf-8")
        policy = ApprovalPolicy(mode="deny_all", audit_log_path=self.audit_log)
        agent = Agent(llm=MockLLM(), registry=self.registry, memory=self.memory, approval=policy)

        result = agent.run("delete keep.txt")
        self.assertEqual(result.status, "completed")
        self.assertTrue(target.exists(), "Denied delete_file must NOT remove file.")
        self.assertIn("did NOT run", result.final_text)
        self.assertEqual(len(policy.history), 1)
        self.assertFalse(policy.history[0]["approved"])

        lines = self.audit_log.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)
        entry = json.loads(lines[0])
        self.assertEqual(entry["tool"], "delete_file")
        self.assertFalse(entry["approved"])

    def test_risky_tool_executes_when_approved(self) -> None:
        policy = ApprovalPolicy(
            mode="custom",
            callback=lambda call, risk: ApprovalDecision(True, "Test approved", "pytest"),
            audit_log_path=self.audit_log,
        )
        agent = Agent(llm=MockLLM(), registry=self.registry, memory=self.memory, approval=policy)
        result = agent.run("write hello.txt: Approved content")
        self.assertEqual(result.status, "completed")
        self.assertEqual((self.workspace / "hello.txt").read_text(encoding="utf-8"), "Approved content")
        self.assertEqual(len(policy.history), 1)
        self.assertTrue(policy.history[0]["approved"])

    def test_max_steps_stops_infinite_loop(self) -> None:
        agent = Agent(
            llm=InfiniteLoopLLM(),
            registry=self.registry,
            memory=self.memory,
            approval=ApprovalPolicy(mode="deny_all"),
            max_steps=3,
        )
        result = agent.run("loop forever")
        self.assertEqual(result.status, "max_steps_reached")
        self.assertEqual(result.steps_used, 3)

    def test_unknown_tool_error_is_fed_back_to_llm(self) -> None:
        agent = Agent(
            llm=BadToolLLM(),
            registry=self.registry,
            memory=self.memory,
            approval=ApprovalPolicy(mode="deny_all"),
        )
        result = agent.run("go to mars")
        self.assertEqual(result.status, "completed")
        self.assertIn("unknown tool 'fly_to_mars'", result.final_text)

    def test_memory_persists_notes_and_trims_without_orphaned_tool_messages(self) -> None:
        self.memory.save_note("RAG", "Chunk documents before keyword or vector search.")
        self.memory.add_message(Message(role="user", content="m1"))
        self.memory.add_message(Message(role="assistant", content="", tool_calls=[]))
        self.memory.add_message(Message(role="tool", content="r1", tool_call_id="1", tool_name="calc"))
        for i in range(6):
            self.memory.add_message(Message(role="user", content=f"msg_{i}"))
        self.memory.save()

        reloaded = MemoryStore(storage_path=self.memory_path, max_messages=6)
        self.assertEqual(len(reloaded.notes), 1)
        self.assertEqual(reloaded.notes[0]["title"], "RAG")
        self.assertTrue(len(reloaded.messages) <= 6)
        if reloaded.messages:
            self.assertNotEqual(reloaded.messages[0].role, "tool")

    def test_prompt_mode_accepts_yes_and_denies_default(self) -> None:
        yes_policy = ApprovalPolicy(mode="prompt", input_fn=lambda _: "y")
        no_policy = ApprovalPolicy(mode="prompt", input_fn=lambda _: "")
        call = ToolCall(id="c1", name="save_note", arguments={"title": "T", "content": "C"})
        self.assertTrue(yes_policy.request_approval(call, "save note").approved)
        self.assertFalse(no_policy.request_approval(call, "save note").approved)


if __name__ == "__main__":
    unittest.main()
