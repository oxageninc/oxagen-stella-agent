"""Pure translation tests: no process, no environment, no disk."""

import pytest
from pydantic import ValidationError

from oxagen_stella_agent.stella_format import (
    StellaReply,
    fail_closed_reply,
    to_oxagen_payload,
    to_stella_decision,
)

SESSION = "sess-1"
CALL_ID = "toolu_abc"


# --- Stella to Oxagen --------------------------------------------------------


def test_session_start_payload_has_only_the_session_event_and_cwd():
    payload = to_oxagen_payload({"event": "SessionStart", "cwd": "/w"}, SESSION)

    assert payload == {"session_id": SESSION, "hook_event_name": "SessionStart", "cwd": "/w"}


def test_user_prompt_submit_payload_carries_the_prompt():
    payload = to_oxagen_payload(
        {"event": "UserPromptSubmit", "cwd": "/w", "prompt": "fix it"}, SESSION
    )

    assert payload == {
        "session_id": SESSION,
        "hook_event_name": "UserPromptSubmit",
        "cwd": "/w",
        "prompt": "fix it",
    }


def test_pre_tool_use_payload_carries_tool_name_input_and_call_id():
    stella = {
        "event": "PreToolUse",
        "cwd": "/w",
        "tool": {"name": "bash", "input": {"command": "ls"}, "read_only": False},
    }

    payload = to_oxagen_payload(stella, SESSION, CALL_ID)

    assert payload == {
        "session_id": SESSION,
        "hook_event_name": "PreToolUse",
        "cwd": "/w",
        "tool_name": "bash",
        "tool_input": {"command": "ls"},
        "tool_use_id": CALL_ID,
    }


def test_post_tool_use_payload_wraps_the_result_in_tool_response():
    stella = {
        "event": "PostToolUse",
        "cwd": "/w",
        "tool": {"name": "bash", "input": {"command": "ls"}, "read_only": False},
        "toolResult": "a.txt",
    }

    payload = to_oxagen_payload(stella, SESSION, CALL_ID)

    assert payload["hook_event_name"] == "PostToolUse"
    assert payload["tool_use_id"] == CALL_ID
    assert payload["tool_response"] == {"output": "a.txt"}
    assert "prompt" not in payload


def test_post_tool_use_without_a_result_still_sends_an_empty_output():
    stella = {"event": "PostToolUse", "tool": {"name": "bash", "input": {}}}

    payload = to_oxagen_payload(stella, SESSION, CALL_ID)

    assert payload["tool_response"] == {"output": ""}


def test_tool_payload_omits_the_call_id_when_none_is_given():
    stella = {"event": "PreToolUse", "tool": {"name": "read", "input": {"path": "a"}}}

    assert "tool_use_id" not in to_oxagen_payload(stella, SESSION)


def test_stop_payload_leaves_out_the_final_text():
    payload = to_oxagen_payload({"event": "Stop", "cwd": "/w", "finalText": "Done."}, SESSION)

    assert payload == {"session_id": SESSION, "hook_event_name": "Stop", "cwd": "/w"}


def test_subagent_start_payload_keeps_the_event_name_and_leaves_out_the_subagent():
    stella = {
        "event": "SubagentStart",
        "cwd": "/w",
        "subagent": {"agentId": "a1", "instructionPreview": "audit x", "depth": 1},
    }

    payload = to_oxagen_payload(stella, SESSION)

    assert payload == {"session_id": SESSION, "hook_event_name": "SubagentStart", "cwd": "/w"}


def test_subagent_stop_payload_keeps_the_event_name():
    stella = {
        "event": "SubagentStop",
        "cwd": "/w",
        "subagent": {"agentId": "a1", "instructionPreview": "audit x", "depth": 1},
        "subagentResult": {"status": "completed", "summary": "ok", "costUsd": 0.01, "steps": 3},
    }

    payload = to_oxagen_payload(stella, SESSION)

    assert payload["hook_event_name"] == "SubagentStop"
    assert set(payload) == {"session_id", "hook_event_name", "cwd"}


def test_payload_ignores_members_it_does_not_know():
    stella = {"event": "SessionStart", "cwd": "/w", "somethingNew": {"a": 1}}

    assert to_oxagen_payload(stella, SESSION)["hook_event_name"] == "SessionStart"


def test_payload_without_an_event_is_rejected():
    with pytest.raises(ValidationError):
        to_oxagen_payload({"cwd": "/w"}, SESSION)


# --- Oxagen to Stella: PreToolUse --------------------------------------------


def _pre(permission: str, reason: str | None = None) -> dict:
    output: dict = {"permissionDecision": permission}
    if reason is not None:
        output["permissionDecisionReason"] = reason
    return {"hookSpecificOutput": output}


def test_pre_tool_use_allow_prints_allow():
    reply = to_stella_decision("PreToolUse", _pre("allow"))

    assert reply.decision == {"action": "allow"}
    assert reply.exit_code == 0


def test_pre_tool_use_deny_prints_deny_with_the_reason():
    reply = to_stella_decision("PreToolUse", _pre("deny", "Denied by rule no-push-main."))

    assert reply.decision == {"action": "deny", "reason": "Denied by rule no-push-main."}
    assert reply.exit_code == 0


def test_pre_tool_use_deny_without_a_reason_still_says_why():
    reply = to_stella_decision("PreToolUse", _pre("deny"))

    assert reply.decision["action"] == "deny"
    assert reply.decision["reason"]


def test_pre_tool_use_ask_prints_require_approval_with_the_reason():
    reply = to_stella_decision("PreToolUse", _pre("ask", "Waiting on Priya."))

    assert reply.decision == {"action": "require_approval", "reason": "Waiting on Priya."}


def test_pre_tool_use_empty_answer_allows():
    assert to_stella_decision("PreToolUse", {}).decision == {"action": "allow"}


def test_pre_tool_use_none_answer_allows():
    assert to_stella_decision("PreToolUse", None).decision == {"action": "allow"}


def test_pre_tool_use_older_block_shape_denies():
    reply = to_stella_decision("PreToolUse", {"decision": "block", "reason": "No pushes."})

    assert reply.decision == {"action": "deny", "reason": "No pushes."}


def test_pre_tool_use_unknown_decision_goes_to_a_person():
    reply = to_stella_decision("PreToolUse", _pre("defer", "later"))

    assert reply.decision["action"] == "require_approval"
    assert "defer" in reply.decision["reason"]
    assert "later" in reply.decision["reason"]


def test_unknown_members_in_the_answer_are_ignored():
    answer = {"hookSpecificOutput": {"permissionDecision": "allow", "extra": 1}, "other": True}

    assert to_stella_decision("PreToolUse", answer).decision == {"action": "allow"}


# --- Oxagen to Stella: UserPromptSubmit and Stop -----------------------------


@pytest.mark.parametrize("event", ["UserPromptSubmit", "Stop"])
def test_block_decision_prints_deny_with_the_reason(event: str):
    reply = to_stella_decision(event, {"decision": "block", "reason": "Budget used."})

    assert reply.decision == {"action": "deny", "reason": "Budget used."}
    assert reply.exit_code == 0


@pytest.mark.parametrize("event", ["UserPromptSubmit", "Stop"])
def test_empty_answer_allows_a_prompt_or_a_stop(event: str):
    assert to_stella_decision(event, {}).decision == {"action": "allow"}


@pytest.mark.parametrize("event", ["UserPromptSubmit", "Stop"])
def test_block_without_a_reason_still_says_why(event: str):
    reply = to_stella_decision(event, {"decision": "block"})

    assert reply.decision["action"] == "deny"
    assert reply.decision["reason"]


# --- Oxagen to Stella: SessionStart ------------------------------------------


def test_session_start_additional_context_prints_raw_text():
    answer = {"hookSpecificOutput": {"additionalContext": "Follow rule no-push-main."}}

    reply = to_stella_decision("SessionStart", answer)

    assert reply.decision is None
    assert reply.render() == "Follow rule no-push-main.\n"


def test_session_start_context_keeps_its_own_trailing_newline():
    answer = {"hookSpecificOutput": {"additionalContext": "Line one.\n"}}

    assert to_stella_decision("SessionStart", answer).render() == "Line one.\n"


def test_session_start_empty_answer_prints_nothing():
    reply = to_stella_decision("SessionStart", {})

    assert reply.render() == ""
    assert reply.exit_code == 0


# --- Oxagen to Stella: continue false ----------------------------------------


def test_continue_false_on_session_start_denies_and_exits_1():
    reply = to_stella_decision("SessionStart", {"continue": False, "stopReason": "Run stopped."})

    assert reply.decision == {"action": "deny", "reason": "Run stopped."}
    assert reply.exit_code == 1


@pytest.mark.parametrize("event", ["PreToolUse", "UserPromptSubmit", "PostToolUse"])
def test_continue_false_on_other_events_prints_a_deny_and_exits_0(event: str):
    reply = to_stella_decision(event, {"continue": False, "stopReason": "Run stopped."})

    assert reply.decision == {"action": "deny", "reason": "Run stopped."}
    assert reply.exit_code == 0


def test_continue_false_beats_an_allow_on_pre_tool_use():
    answer = {**_pre("allow"), "continue": False, "stopReason": "Run stopped."}

    assert to_stella_decision("PreToolUse", answer).decision["action"] == "deny"


def test_continue_false_on_stop_does_not_hold_the_turn_open():
    reply = to_stella_decision("Stop", {"continue": False, "stopReason": "Run stopped."})

    assert reply.render() == ""


def test_continue_true_changes_nothing():
    assert to_stella_decision("PreToolUse", {"continue": True}).decision == {"action": "allow"}


# --- Observe-only events -----------------------------------------------------


@pytest.mark.parametrize("event", ["PostToolUse", "SubagentStart", "SubagentStop"])
def test_observe_only_events_print_nothing_even_when_oxagen_says_deny(event: str):
    reply = to_stella_decision(event, {"decision": "block", "reason": "No."})

    assert reply.render() == ""
    assert reply.exit_code == 0


# --- Fail closed --------------------------------------------------------------


@pytest.mark.parametrize("event", ["PreToolUse", "UserPromptSubmit"])
def test_fail_closed_denies_gated_events_with_exit_1(event: str):
    reply = fail_closed_reply(event, "the Oxagen hook timed out after 50 seconds")

    assert reply.decision == {
        "action": "deny",
        "reason": "Oxagen could not check this step: the Oxagen hook timed out after 50 seconds",
    }
    assert reply.exit_code == 1


@pytest.mark.parametrize(
    "event", ["SessionStart", "PostToolUse", "Stop", "SubagentStart", "SubagentStop"]
)
def test_fail_closed_on_observe_only_events_exits_0_with_a_note_and_no_stdout(event: str):
    reply = fail_closed_reply(event, "OXAGEN_HOOK not set")

    assert reply.render() == ""
    assert reply.exit_code == 0
    assert reply.note == "Oxagen could not check this step: OXAGEN_HOOK not set"


def test_fail_closed_denies_when_the_event_is_unknown():
    reply = fail_closed_reply(None, "Stella sent a hook payload this shim cannot read")

    assert reply.decision["action"] == "deny"
    assert reply.exit_code == 1


# --- Rendering ----------------------------------------------------------------


def test_render_prints_one_json_line_for_a_decision():
    assert StellaReply(decision={"action": "allow"}).render() == '{"action": "allow"}\n'


def test_render_never_prints_the_note():
    assert StellaReply(note="hidden").render() == ""
