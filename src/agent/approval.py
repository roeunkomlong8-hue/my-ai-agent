"""Human-in-the-loop approval gate and audit logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agent.types import ApprovalDecision, ToolCall

ApprovalCallback = Callable[[ToolCall, str], ApprovalDecision]


class ApprovalPolicy:
    """Gates risky tool calls behind an explicit approval decision."""

    def __init__(
        self,
        mode: str = "prompt",
        callback: ApprovalCallback | None = None,
        audit_log_path: str | Path | None = None,
        input_fn: Callable[[str], str] = input,
    ) -> None:
        if mode not in {"prompt", "approve_all", "deny_all", "custom"}:
            raise ValueError(f"Unsupported approval mode: {mode}")
        if mode == "custom" and callback is None:
            raise ValueError("callback is required when mode='custom'")
        self.mode = mode
        self.callback = callback
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        self.input_fn = input_fn
        self.history: list[dict[str, object]] = []

    def request_approval(self, tool_call: ToolCall, risk_summary: str) -> ApprovalDecision:
        """Evaluate whether a tool call is approved and record an audit entry."""
        if self.mode == "approve_all":
            decision = ApprovalDecision(
                approved=True,
                reason="Auto-approved by policy (mode=approve_all)",
                decided_by="policy:approve_all",
            )
        elif self.mode == "deny_all":
            decision = ApprovalDecision(
                approved=False,
                reason="Blocked by strict read-only policy (mode=deny_all)",
                decided_by="policy:deny_all",
            )
        elif self.mode == "custom" and self.callback is not None:
            decision = self.callback(tool_call, risk_summary)
        else:
            decision = self._prompt_user(tool_call, risk_summary)

        self._record(tool_call, risk_summary, decision)
        return decision

    def _prompt_user(self, tool_call: ToolCall, risk_summary: str) -> ApprovalDecision:
        print("\n[APPROVAL REQUIRED]")
        print(f"  Tool   : {tool_call.name}")
        print(f"  Action : {risk_summary}")
        print(f"  Args   : {json.dumps(tool_call.arguments, ensure_ascii=False)}")
        try:
            answer = self.input_fn("  Approve this action? [y/N]: ").strip().lower()
        except EOFError:
            return ApprovalDecision(
                approved=False,
                reason="No interactive input available; defaulting to deny.",
                decided_by="human:eof",
            )
        if answer in {"y", "yes"}:
            return ApprovalDecision(
                approved=True,
                reason="Approved interactively by user.",
                decided_by="human:cli",
            )
        return ApprovalDecision(
            approved=False,
            reason="Denied interactively by user.",
            decided_by="human:cli",
        )

    def _record(
        self,
        tool_call: ToolCall,
        risk_summary: str,
        decision: ApprovalDecision,
    ) -> None:
        entry: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": tool_call.name,
            "call_id": tool_call.id,
            "arguments": tool_call.arguments,
            "risk_summary": risk_summary,
            "approved": decision.approved,
            "reason": decision.reason,
            "decided_by": decision.decided_by,
        }
        self.history.append(entry)
        if self.audit_log_path is not None:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
