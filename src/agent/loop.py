"""Core ReAct / tool-calling loop with human-in-the-loop approval and tracing."""

from __future__ import annotations

from agent.approval import ApprovalPolicy
from agent.llm import LLMProvider
from agent.memory import MemoryStore
from agent.prompts import SYSTEM_PROMPT
from agent.tools import ToolRegistry
from agent.types import AgentRunResult, Message, ToolCall, ToolResult, TraceEvent


class Agent:
    """Executes bounded reasoning-and-tool loops with approval guardrails."""

    def __init__(
        self,
        llm: LLMProvider,
        registry: ToolRegistry,
        memory: MemoryStore,
        approval: ApprovalPolicy | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 6,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.llm = llm
        self.registry = registry
        self.memory = memory
        self.approval = approval or ApprovalPolicy(mode="prompt")
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, user_input: str) -> AgentRunResult:
        self.memory.add_message(Message(role="user", content=user_input))
        trace: list[TraceEvent] = []
        provider_state: dict[str, object] = {}
        schemas = self.registry.schemas()

        for step in range(1, self.max_steps + 1):
            context = self.memory.get_context(self.system_prompt)
            response = self.llm.generate(
                messages=context,
                tools=schemas,
                provider_state=provider_state,
            )
            provider_state = dict(response.provider_state)

            if not response.tool_calls:
                final_text = response.text.strip() or "(no response)"
                self.memory.add_message(Message(role="assistant", content=final_text))
                self.memory.save()
                trace.append(TraceEvent(step=step, event="final_answer", detail={"text": final_text}))
                return AgentRunResult(
                    final_text=final_text,
                    steps_used=step,
                    status="completed",
                    trace=trace,
                )

            self.memory.add_message(
                Message(role="assistant", content=response.text, tool_calls=response.tool_calls)
            )
            for call in response.tool_calls:
                trace.append(
                    TraceEvent(
                        step=step,
                        event="tool_call",
                        detail={"name": call.name, "arguments": call.arguments},
                    )
                )
                result = self._run_with_approval(call)
                trace.append(
                    TraceEvent(
                        step=step,
                        event="tool_result",
                        detail={
                            "name": result.name,
                            "is_error": result.is_error,
                            "denied_by_user": result.denied_by_user,
                            "content": result.content,
                        },
                    )
                )
                self.memory.add_message(
                    Message(
                        role="tool",
                        content=result.content,
                        tool_call_id=result.call_id,
                        tool_name=result.name,
                    )
                )

        fallback = (
            f"Stopped after reaching max_steps={self.max_steps} to prevent an infinite loop."
        )
        self.memory.add_message(Message(role="assistant", content=fallback))
        self.memory.save()
        trace.append(TraceEvent(step=self.max_steps, event="max_steps_reached", detail={}))
        return AgentRunResult(
            final_text=fallback,
            steps_used=self.max_steps,
            status="max_steps_reached",
            trace=trace,
        )

    def _run_with_approval(self, call: ToolCall) -> ToolResult:
        spec = self.registry.get(call.name)
        if spec is None:
            output, is_error = self.registry.execute(call.name, call.arguments)
            return ToolResult(call_id=call.id, name=call.name, content=output, is_error=is_error)

        validation_error = self.registry.validate_args(spec, call.arguments)
        if validation_error is not None:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=f"Error: {validation_error}",
                is_error=True,
            )

        if spec.requires_approval:
            decision = self.approval.request_approval(call, spec.risk_summary)
            if not decision.approved:
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    content=f"Action denied by approval gate: {decision.reason}",
                    is_error=False,
                    denied_by_user=True,
                )

        output, is_error = self.registry.execute(call.name, call.arguments)
        return ToolResult(call_id=call.id, name=call.name, content=output, is_error=is_error)
