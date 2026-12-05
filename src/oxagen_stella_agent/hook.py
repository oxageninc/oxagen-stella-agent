"""The Stella hook shim, run as `oxagen-stella-agent hook`.

Stella runs this command once per hook event, with one JSON object on stdin.
The shim turns that object into the payload `oxagen hook` reads, runs the command
in `OXAGEN_HOOK`, and prints Stella's decision on stdout. Stella reads nothing
else from stdout, so the shim never prints anything but a decision or, for
`SessionStart`, the text for Stella's system prompt.

When Oxagen cannot check a step, the shim fails closed on the events where Stella
honors a deny (`PreToolUse` and `UserPromptSubmit`). On every other event it
exits 0 and writes the reason to stderr.
"""

import json
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from pydantic import ValidationError

from oxagen_stella_agent.ledger import ToolCallLedger, new_tool_use_id
from oxagen_stella_agent.oxagen_hook import DEFAULT_TIMEOUT_S, OxagenHookError, run_oxagen_hook
from oxagen_stella_agent.stella_format import (
    StellaHookPayload,
    StellaReply,
    fail_closed_reply,
    to_oxagen_payload,
    to_stella_decision,
)

HOOK_EVENTS = (
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "Stop",
    "SubagentStart",
    "SubagentStop",
)

_TOOL_EVENTS = ("PreToolUse", "PostToolUse")


@dataclass(frozen=True)
class HookOutcome:
    """What the shim process writes and returns."""

    stdout: str
    stderr: str
    exit_code: int


def handle_event(
    raw: str,
    env: Mapping[str, str],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> HookOutcome:
    """Handle one Stella hook event. `raw` is Stella's stdin and `env` is the environment."""
    event = _peek_event(raw)
    if event is not None and event not in HOOK_EVENTS:
        return HookOutcome(stdout="", stderr="", exit_code=0)
    notes: list[str] = []
    try:
        reply = _decide(raw, event, env, timeout_s, notes)
    except Exception as exc:
        reply = fail_closed_reply(event, f"internal error ({type(exc).__name__})")
    return _finish(reply, notes)


def _decide(
    raw: str,
    event: str | None,
    env: Mapping[str, str],
    timeout_s: float,
    notes: list[str],
) -> StellaReply:
    try:
        payload = StellaHookPayload.model_validate_json(raw)
    except ValidationError:
        return fail_closed_reply(event, "Stella sent a hook payload this shim cannot read")
    if payload.event in _TOOL_EVENTS and payload.tool is None:
        return fail_closed_reply(payload.event, "Stella sent a tool event with no tool")

    command = env.get("OXAGEN_HOOK", "").strip()
    session_id = env.get("OXAGEN_SESSION_ID", "").strip()
    if not command or not session_id:
        missing = [
            name
            for name, value in (("OXAGEN_HOOK", command), ("OXAGEN_SESSION_ID", session_id))
            if not value
        ]
        return fail_closed_reply(payload.event, f"{' and '.join(missing)} not set")

    ledger = ToolCallLedger(session_id, env.get("TMPDIR"))
    tool_use_id = _pair_tool_call(ledger, payload, notes)
    try:
        answer = run_oxagen_hook(
            command,
            to_oxagen_payload(payload, session_id, tool_use_id),
            timeout_s=timeout_s,
        )
    except OxagenHookError as exc:
        reply = fail_closed_reply(payload.event, str(exc))
    else:
        reply = to_stella_decision(payload.event, answer)

    if payload.event == "PreToolUse" and payload.tool and tool_use_id:
        if reply.decision and reply.decision.get("action") == "deny":
            # A denied call never reaches PostToolUse, so its ID must not pair with a later call.
            _ledger_call(notes, ledger.discard, payload.tool.name, payload.tool.input, tool_use_id)
    if payload.event == "Stop":
        _ledger_call(notes, ledger.clear)
    return reply


def _pair_tool_call(
    ledger: ToolCallLedger,
    payload: StellaHookPayload,
    notes: list[str],
) -> str | None:
    """Return the tool call ID for a tool event, or None for any other event."""
    if payload.tool is None or payload.event not in _TOOL_EVENTS:
        return None
    method = ledger.push if payload.event == "PreToolUse" else ledger.pop
    try:
        return method(payload.tool.name, payload.tool.input)
    except OSError as exc:
        notes.append(f"Could not pair this call with its result ({exc.strerror or exc}).")
        return new_tool_use_id()


def _ledger_call(notes: list[str], method: Callable[..., object], *args: object) -> None:
    try:
        method(*args)
    except OSError as exc:
        notes.append(f"Could not update the call ledger ({exc.strerror or exc}).")


def _peek_event(raw: str) -> str | None:
    """Read the event name without validating the rest, so a bad payload still fails by event."""
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if isinstance(data, dict) and isinstance(data.get("event"), str):
        return data["event"]
    return None


def _finish(reply: StellaReply, notes: list[str]) -> HookOutcome:
    lines = [*notes, *([reply.note] if reply.note else [])]
    stderr = "".join(f"{line}\n" for line in lines)
    return HookOutcome(stdout=reply.render(), stderr=stderr, exit_code=reply.exit_code)


def main() -> int:
    """Read one event from stdin, write one decision to stdout, and return the exit code."""
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    outcome = handle_event(raw, os.environ)
    sys.stdout.buffer.write(outcome.stdout.encode("utf-8"))
    sys.stdout.buffer.flush()
    if outcome.stderr:
        sys.stderr.write(outcome.stderr)
        sys.stderr.flush()
    return outcome.exit_code
