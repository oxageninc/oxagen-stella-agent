"""Translate between Stella's hook format and the format `oxagen hook --agent` reads.

Newer Oxagen CLIs translate Stella's format themselves
(`oxagen hook --agent <name> --format stella`). When `oxagen hook --help` lists
`--format`, Stella's hook command can be that command directly and this module
is not needed.

Stella runs a hook command once per event and sends one JSON object on stdin.
Oxagen reads a Claude-Code-shaped JSON object instead. This module converts
both directions with two pure functions, so you can test them without a
process and copy them into your own agent:

- `to_oxagen_payload(stella_payload, session_id, tool_use_id)`
- `to_stella_decision(event, oxagen_answer)`

Nothing here starts a process, reads the environment, or touches the disk.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# Events where Stella honors a deny, so a failed check must deny.
GATED_EVENTS = frozenset({"PreToolUse", "UserPromptSubmit"})

DEFAULT_DENY_REASON = "Denied by Oxagen."
DEFAULT_BLOCK_REASON = "Blocked by Oxagen."
DEFAULT_APPROVAL_REASON = "Oxagen routed this step to a person."
DEFAULT_STOP_REASON = "Oxagen stopped this run."


class _Wire(BaseModel):
    """Base for every parsed payload: unknown members are ignored, aliases or names work."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)


# --- What Stella sends -------------------------------------------------------


class StellaTool(_Wire):
    name: str
    input: Any = Field(default_factory=dict)
    read_only: bool = False


class StellaSubagent(_Wire):
    agent_id: str | None = Field(default=None, alias="agentId")
    instruction_preview: str | None = Field(default=None, alias="instructionPreview")
    depth: int | None = None


class StellaSubagentResult(_Wire):
    status: str | None = None
    summary: str | None = None
    cost_usd: float | None = Field(default=None, alias="costUsd")
    steps: int | None = None


class StellaHookPayload(_Wire):
    """One Stella hook event. Stella omits absent fields and sends no session or call ID."""

    event: str
    cwd: str | None = None
    prompt: str | None = None
    tool: StellaTool | None = None
    tool_result: Any = Field(default=None, alias="toolResult")
    final_text: str | None = Field(default=None, alias="finalText")
    subagent: StellaSubagent | None = None
    subagent_result: StellaSubagentResult | None = Field(default=None, alias="subagentResult")


# --- What Oxagen answers -----------------------------------------------------


class OxagenSpecificOutput(_Wire):
    permission_decision: str | None = Field(default=None, alias="permissionDecision")
    permission_decision_reason: str | None = Field(default=None, alias="permissionDecisionReason")
    additional_context: str | None = Field(default=None, alias="additionalContext")


class OxagenAnswer(_Wire):
    """The JSON that `oxagen hook` prints. An empty object means no objection."""

    decision: str | None = None
    reason: str | None = None
    continue_: bool | None = Field(default=None, alias="continue")
    stop_reason: str | None = Field(default=None, alias="stopReason")
    hook_specific_output: OxagenSpecificOutput | None = Field(
        default=None, alias="hookSpecificOutput"
    )


# --- What the shim prints for Stella -----------------------------------------


@dataclass(frozen=True)
class StellaReply:
    """What the hook shim hands back to Stella.

    `decision` is a Stella decision object printed as one JSON line. `text` is raw
    text for `SessionStart`, which Stella appends to its system prompt. `exit_code`
    is the shim's exit code, and Stella treats any non-zero code as a deny. `note`
    is a message for stderr, never for stdout.
    """

    decision: dict[str, Any] | None = None
    text: str | None = None
    exit_code: int = 0
    note: str | None = None

    def render(self) -> str:
        """Return the exact text for stdout. Nothing else may reach stdout."""
        if self.text is not None:
            return self.text
        if self.decision is not None:
            return json.dumps(self.decision) + "\n"
        return ""


# --- Stella to Oxagen --------------------------------------------------------


def to_oxagen_payload(
    stella_payload: StellaHookPayload | Mapping[str, Any],
    session_id: str,
    tool_use_id: str | None = None,
) -> dict[str, Any]:
    """Build the Claude-Code-shaped payload that `oxagen hook --agent` reads.

    Raises `pydantic.ValidationError` when `stella_payload` is not a Stella hook payload.
    """
    payload = _coerce_payload(stella_payload)
    out: dict[str, Any] = {"session_id": session_id, "hook_event_name": payload.event}
    if payload.cwd is not None:
        out["cwd"] = payload.cwd
    if payload.event == "UserPromptSubmit" and payload.prompt is not None:
        out["prompt"] = payload.prompt
    if payload.tool is not None:
        out["tool_name"] = payload.tool.name
        out["tool_input"] = payload.tool.input
        if tool_use_id is not None:
            out["tool_use_id"] = tool_use_id
    if payload.event == "PostToolUse":
        output = payload.tool_result if payload.tool_result is not None else ""
        out["tool_response"] = {"output": output}
    return out


# --- Oxagen to Stella --------------------------------------------------------


def to_stella_decision(
    event: str,
    oxagen_answer: OxagenAnswer | Mapping[str, Any] | None,
) -> StellaReply:
    """Translate Oxagen's answer for `event` into what Stella reads.

    Stella honors a decision on `PreToolUse` (allow, deny, require_approval),
    `UserPromptSubmit` (deny), and `Stop` (deny holds the turn open once).
    `PostToolUse` and the `Subagent*` events are observe-only, so they print nothing
    unless Oxagen stops the run. Unknown members of the answer are ignored.
    """
    answer = _coerce_answer(oxagen_answer)
    if answer.continue_ is False:
        return _stopped_reply(event, answer)
    if event == "PreToolUse":
        return _pre_tool_reply(answer)
    if event in ("UserPromptSubmit", "Stop"):
        return _prompt_or_stop_reply(answer)
    if event == "SessionStart":
        specific = answer.hook_specific_output
        context = specific.additional_context if specific else None
        return StellaReply(text=_with_newline(context)) if context else StellaReply()
    return StellaReply()


def fail_closed_reply(event: str | None, why: str) -> StellaReply:
    """Answer for a step Oxagen could not check.

    A gated event (a tool call or a prompt) is denied and the shim exits 1. Any other
    event exits 0 with the reason on stderr only. An unknown event counts as gated,
    because the shim cannot tell which step it failed to check.
    """
    message = f"Oxagen could not check this step: {why}"
    if event is None or event in GATED_EVENTS:
        reply = _deny(message, exit_code=1)
        return StellaReply(decision=reply.decision, exit_code=1, note=message)
    return StellaReply(note=message)


# --- Helpers -----------------------------------------------------------------


def _coerce_payload(value: StellaHookPayload | Mapping[str, Any]) -> StellaHookPayload:
    if isinstance(value, StellaHookPayload):
        return value
    return StellaHookPayload.model_validate(value)


def _coerce_answer(value: OxagenAnswer | Mapping[str, Any] | None) -> OxagenAnswer:
    if value is None:
        return OxagenAnswer()
    if isinstance(value, OxagenAnswer):
        return value
    return OxagenAnswer.model_validate(value)


def _allow() -> StellaReply:
    return StellaReply(decision={"action": "allow"})


def _deny(reason: str, *, exit_code: int = 0) -> StellaReply:
    return StellaReply(decision={"action": "deny", "reason": reason}, exit_code=exit_code)


def _require_approval(reason: str) -> StellaReply:
    return StellaReply(decision={"action": "require_approval", "reason": reason})


def _with_newline(text: str) -> str:
    return text if text.endswith("\n") else text + "\n"


def _stopped_reply(event: str, answer: OxagenAnswer) -> StellaReply:
    """Oxagen said `continue: false`. Stella has no stop-the-run decision, so deny."""
    if event == "Stop":
        # A deny on Stop would hold the turn open, the opposite of what Oxagen asked for.
        return StellaReply()
    reason = answer.stop_reason or answer.reason or DEFAULT_STOP_REASON
    # Stella cannot veto a session start any other way than a non-zero exit.
    return _deny(reason, exit_code=1 if event == "SessionStart" else 0)


def _pre_tool_reply(answer: OxagenAnswer) -> StellaReply:
    specific = answer.hook_specific_output
    decision = specific.permission_decision if specific else None
    reason = specific.permission_decision_reason if specific else None
    if decision is None:
        # The older Claude Code shape: {"decision": "block", "reason": "..."}.
        if answer.decision == "block":
            return _deny(answer.reason or DEFAULT_BLOCK_REASON)
        return _allow()
    if decision == "allow":
        return _allow()
    if decision == "deny":
        return _deny(reason or DEFAULT_DENY_REASON)
    if decision == "ask":
        return _require_approval(reason or DEFAULT_APPROVAL_REASON)
    # A newer Oxagen may say something this shim does not know. Route it to a person.
    detail = f"Oxagen returned the unknown decision '{decision}'."
    return _require_approval(f"{detail} {reason}" if reason else detail)


def _prompt_or_stop_reply(answer: OxagenAnswer) -> StellaReply:
    if answer.decision == "block":
        return _deny(answer.reason or DEFAULT_BLOCK_REASON)
    return _allow()
