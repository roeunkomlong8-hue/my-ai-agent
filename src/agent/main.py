"""CLI entry point for interactive chat, guided demo, and approval evals."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from agent.approval import ApprovalPolicy
from agent.llm import MockLLM, build_llm
from agent.loop import Agent
from agent.memory import MemoryStore
from agent.tools import build_default_registry
from agent.types import ApprovalDecision, ToolCall


def run_demo() -> None:
    """Demonstrate read-only tools, approved write, and denied delete."""
    print("=== Agentic AI Guided Demo (Offline MockLLM) ===")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        workspace = root / "workspace"
        workspace.mkdir()
        (workspace / "notes.md").write_text(
            "Agentic AI requires a tool loop, memory, RAG, and human approval.\n",
            encoding="utf-8",
        )
        memory = MemoryStore(storage_path=root / "memory.json")

        def demo_gate(call: ToolCall, risk_summary: str) -> ApprovalDecision:
            if call.name == "delete_file":
                print(f"[APPROVAL GATE] DENY  {call.name} ({risk_summary})")
                return ApprovalDecision(False, "Demo protects workspace files.", "demo:policy")
            print(f"[APPROVAL GATE] ALLOW {call.name} ({risk_summary})")
            return ApprovalDecision(True, "Demo allows safe note/file creation.", "demo:policy")

        agent = Agent(
            llm=MockLLM(),
            registry=build_default_registry(workspace, memory),
            memory=memory,
            approval=ApprovalPolicy(mode="custom", callback=demo_gate, audit_log_path=root / "audit.jsonl"),
        )
        prompts = [
            "calculate (15 + 5) * 4",
            "search approval",
            "write demo.txt: Hello agentic world!",
            "delete demo.txt",
        ]
        for prompt in prompts:
            print(f"\nUser > {prompt}")
            result = agent.run(prompt)
            print(f"Agent ({result.steps_used} steps, {result.status}) > {result.final_text}")

        still_exists = (workspace / "demo.txt").exists()
        print(f"\nSafety check: demo.txt still exists after denied delete = {still_exists}")
        print(f"Audit log entries recorded = {len(agent.approval.history)}")


def build_agent_from_args(args: argparse.Namespace) -> Agent:
    workspace = Path(args.workspace or os.getenv("AGENT_WORKSPACE", "./workspace_sample"))
    memory_path = Path(os.getenv("AGENT_MEMORY_PATH", "./.agent_data/memory.json"))
    audit_log = Path(os.getenv("AGENT_AUDIT_LOG", "./.agent_data/approval_audit.jsonl"))
    approval_mode = args.approval_mode or os.getenv("AGENT_APPROVAL_MODE", "prompt")
    max_steps = int(os.getenv("AGENT_MAX_STEPS", "6"))

    memory = MemoryStore(storage_path=memory_path)
    registry = build_default_registry(workspace=workspace, memory=memory)
    approval = ApprovalPolicy(mode=approval_mode, audit_log_path=audit_log)
    llm = build_llm(provider=args.provider)
    return Agent(llm=llm, registry=registry, memory=memory, approval=approval, max_steps=max_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="My AI Agent — learning CLI")
    parser.add_argument("--provider", choices=["mock", "ollama", "gemini"], default=None)
    parser.add_argument("--workspace", default=None, help="Sandboxed workspace directory")
    parser.add_argument(
        "--approval-mode",
        choices=["prompt", "approve_all", "deny_all"],
        default=None,
    )
    parser.add_argument("--trace", action="store_true", help="Print step-by-step tool trace")
    parser.add_argument("--demo", action="store_true", help="Run non-interactive offline demo")
    args = parser.parse_args()

    if args.demo:
        run_demo()
        return

    agent = build_agent_from_args(args)
    print("my-ai-agent ready. Type 'exit' to quit.")
    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if user_input.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        if not user_input:
            continue
        result = agent.run(user_input)
        print(f"Agent > {result.final_text}")
        if args.trace:
            for event in result.trace:
                print(f"  [step {event.step}] {event.event}: {event.detail}")


if __name__ == "__main__":
    main()
