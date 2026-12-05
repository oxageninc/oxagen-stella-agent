"""Tests for the hook shim, run in this process with a fake `oxagen hook`."""

import json
from pathlib import Path

import pytest

from oxagen_stella_agent import hook as hook_module
from oxagen_stella_agent.hook import HOOK_EVENTS, handle_event
from oxagen_stella_agent.ledger import ToolCallLedger

TOOL = {"name": "bash", "input": {"command": "ls"}, "read_only": False}
SUBAGENT = {"agentId": "a1", "instructionPreview": "audit x", "depth": 1}

EVENT_FIELDS = {
    "SessionStart": {},
    "UserPromptSubmit": {"prompt": "fix it"},
    "PreToolUse": {"tool": TOOL},
    "PostToolUse": {"tool": TOOL, "toolResult": "a.txt"},
    "Stop": {"finalText": "Done."},
    "SubagentStart": {"subagent": SUBAGENT},
    "SubagentStop": {
        "subagent": SUBAGENT,
        "subagentResult": {"status": "completed", "summary": "ok", "costUsd": 0.01, "steps": 3},
    },
}
GATED = ["PreToolUse", "UserPromptSubmit"]
OBSERVE_ONLY = ["SessionStart", "PostToolUse", "Stop", "SubagentStart", "SubagentStop"]


def event_json(event: str, **fields: object) -> str:
    return json.dumps({"event": event, "cwd": "/w", **(fields or EVENT_FIELDS[event])})


def pending_ids(env: dict[str, str]) -> dict[str, list[str]]:
    ledger = ToolCallLedger(env["OXAGEN_SESSION_ID"], env["TMPDIR"])
    return json.loads(ledger.path.read_text())["pending"]


def allow() -> dict:
    return {"hookSpecificOutput": {"permissionDecision": "allow"}}


# --- Decisions ----------------------------------------------------------------


def test_pre_tool_use_allow_prints_allow_and_sends_the_claude_shape(
    fake_oxagen, hook_env: dict[str, str]
):
    fake_oxagen.answer(allow())

    outcome = handle_event(event_json("PreToolUse"), hook_env)

    assert outcome.exit_code == 0
    assert json.loads(outcome.stdout) == {"action": "allow"}
    assert outcome.stderr == ""
    sent = fake_oxagen.payloads()[0]
    assert sent["session_id"] == "sess-1"
    assert sent["hook_event_name"] == "PreToolUse"
    assert sent["cwd"] == "/w"
    assert sent["tool_name"] == "bash"
    assert sent["tool_input"] == {"command": "ls"}
    assert sent["tool_use_id"].startswith("toolu_")


def test_pre_tool_use_deny_prints_deny_with_oxagens_reason(
    fake_oxagen, hook_env: dict[str, str]
):
    fake_oxagen.answer(
        {
            "hookSpecificOutput": {
                "permissionDecision": "deny",
                "permissionDecisionReason": "Denied by rule no-push-main.",
            }
        }
    )

    outcome = handle_event(event_json("PreToolUse"), hook_env)

    assert outcome.exit_code == 0
    assert json.loads(outcome.stdout) == {
        "action": "deny",
        "reason": "Denied by rule no-push-main.",
    }


def test_a_denied_call_leaves_no_id_behind_to_pair_with_a_later_call(
    fake_oxagen, hook_env: dict[str, str]
):
    fake_oxagen.answer({"hookSpecificOutput": {"permissionDecision": "deny"}})
    handle_event(event_json("PreToolUse"), hook_env)
    assert pending_ids(hook_env) == {}

    fake_oxagen.answer(allow())
    handle_event(event_json("PreToolUse"), hook_env)
    handle_event(event_json("PostToolUse"), hook_env)

    pre_id = fake_oxagen.payloads()[1]["tool_use_id"]
    post_id = fake_oxagen.payloads()[2]["tool_use_id"]
    assert pre_id == post_id


def test_pre_tool_use_ask_prints_require_approval_and_keeps_the_id(
    fake_oxagen, hook_env: dict[str, str]
):
    fake_oxagen.answer(
        {
            "hookSpecificOutput": {
                "permissionDecision": "ask",
                "permissionDecisionReason": "Waiting on Priya, rule release-branch.",
            }
        }
    )

    outcome = handle_event(event_json("PreToolUse"), hook_env)

    assert json.loads(outcome.stdout) == {
        "action": "require_approval",
        "reason": "Waiting on Priya, rule release-branch.",
    }
    assert sum(len(ids) for ids in pending_ids(hook_env).values()) == 1


def test_user_prompt_submit_block_prints_deny_and_sends_the_prompt(
    fake_oxagen, hook_env: dict[str, str]
):
    fake_oxagen.answer({"decision": "block", "reason": "Budget used."})

    outcome = handle_event(event_json("UserPromptSubmit"), hook_env)

    assert json.loads(outcome.stdout) == {"action": "deny", "reason": "Budget used."}
    assert outcome.exit_code == 0
    assert fake_oxagen.payloads()[0]["prompt"] == "fix it"


def test_stop_block_prints_deny_and_still_clears_the_ledger(
    fake_oxagen, hook_env: dict[str, str]
):
    handle_event(event_json("PreToolUse"), hook_env)
    ledger = ToolCallLedger(hook_env["OXAGEN_SESSION_ID"], hook_env["TMPDIR"])
    assert ledger.path.exists()
    fake_oxagen.answer({"decision": "block", "reason": "Add a test first."})

    outcome = handle_event(event_json("Stop"), hook_env)

    assert json.loads(outcome.stdout) == {"action": "deny", "reason": "Add a test first."}
    assert not ledger.path.exists()


def test_session_start_context_prints_as_raw_text(
    fake_oxagen, hook_env: dict[str, str]
):
    fake_oxagen.answer({"hookSpecificOutput": {"additionalContext": "Follow rule no-push-main."}})

    outcome = handle_event(event_json("SessionStart"), hook_env)

    assert outcome.stdout == "Follow rule no-push-main.\n"
    assert outcome.exit_code == 0


def test_session_start_continue_false_denies_and_exits_1(
    fake_oxagen, hook_env: dict[str, str]
):
    fake_oxagen.answer({"continue": False, "stopReason": "The run is stopped."})

    outcome = handle_event(event_json("SessionStart"), hook_env)

    assert json.loads(outcome.stdout) == {"action": "deny", "reason": "The run is stopped."}
    assert outcome.exit_code == 1


@pytest.mark.parametrize("event", ["PostToolUse", "SubagentStart", "SubagentStop"])
def test_observe_only_events_print_nothing_when_the_check_passes(
    fake_oxagen, hook_env: dict[str, str], event: str
):
    outcome = handle_event(event_json(event), hook_env)

    assert outcome.stdout == ""
    assert outcome.exit_code == 0
    assert outcome.stderr == ""


@pytest.mark.parametrize("event", HOOK_EVENTS)
def test_every_event_reaches_oxagen_with_its_name_and_the_session_id(
    fake_oxagen, hook_env: dict[str, str], event: str
):
    handle_event(event_json(event), hook_env)

    sent = fake_oxagen.payloads()[0]
    assert sent["hook_event_name"] == event
    assert sent["session_id"] == "sess-1"
    assert sent["cwd"] == "/w"


def test_an_event_this_shim_does_not_know_is_ignored(
    fake_oxagen, hook_env: dict[str, str]
):
    outcome = handle_event(json.dumps({"event": "PreCompact", "cwd": "/w"}), hook_env)

    assert (outcome.stdout, outcome.stderr, outcome.exit_code) == ("", "", 0)
    assert fake_oxagen.calls() == []


# --- Pre and Post pairing ------------------------------------------------------


def test_post_tool_use_carries_the_id_and_result_of_its_pre(
    fake_oxagen, hook_env: dict[str, str]
):
    handle_event(event_json("PreToolUse"), hook_env)
    handle_event(event_json("PostToolUse"), hook_env)

    pre, post = fake_oxagen.payloads()
    assert pre["tool_use_id"] == post["tool_use_id"]
    assert post["hook_event_name"] == "PostToolUse"
    assert post["tool_response"] == {"output": "a.txt"}


def test_two_identical_calls_in_flight_pair_in_the_order_they_started(
    fake_oxagen, hook_env: dict[str, str]
):
    for event in ("PreToolUse", "PreToolUse", "PostToolUse", "PostToolUse"):
        handle_event(event_json(event), hook_env)

    first_pre, second_pre, first_post, second_post = (
        payload["tool_use_id"] for payload in fake_oxagen.payloads()
    )
    assert first_pre != second_pre
    assert (first_post, second_post) == (first_pre, second_pre)


def test_stop_clears_the_ledger_for_the_session(
    fake_oxagen, hook_env: dict[str, str]
):
    handle_event(event_json("PreToolUse"), hook_env)
    ledger = ToolCallLedger(hook_env["OXAGEN_SESSION_ID"], hook_env["TMPDIR"])
    assert ledger.path.exists()

    handle_event(event_json("Stop"), hook_env)

    assert not ledger.path.exists()


def test_a_ledger_that_cannot_be_written_costs_the_pairing_not_the_check(
    fake_oxagen, hook_env: dict[str, str], tmp_path: Path
):
    not_a_directory = tmp_path / "plain-file"
    not_a_directory.write_text("x", encoding="utf-8")
    env = {**hook_env, "TMPDIR": str(not_a_directory)}

    outcome = handle_event(event_json("PreToolUse"), env)

    assert json.loads(outcome.stdout) == {"action": "allow"}
    assert "Could not pair this call" in outcome.stderr
    assert fake_oxagen.payloads()[0]["tool_use_id"].startswith("toolu_")


# --- Fail closed ----------------------------------------------------------------

FAILURES = ["missing_hook", "missing_session", "non_zero_exit", "timeout", "garbage", "no_start"]


def break_the_check(mode: str, env: dict[str, str], fake) -> tuple[dict[str, str], float]:
    """Return an environment where Oxagen cannot answer, and the timeout to use with it."""
    broken = dict(env)
    timeout = 30.0
    if mode == "missing_hook":
        del broken["OXAGEN_HOOK"]
    elif mode == "missing_session":
        del broken["OXAGEN_SESSION_ID"]
    elif mode == "non_zero_exit":
        fake.answer("{}", exit_code=2, stderr="login expired")
    elif mode == "timeout":
        fake.answer(sleep=5)
        timeout = 0.5
    elif mode == "garbage":
        fake.answer("this is not json")
    elif mode == "no_start":
        broken["OXAGEN_HOOK"] = "/nonexistent/oxagen hook --agent x"
    return broken, timeout


@pytest.mark.parametrize("mode", FAILURES)
@pytest.mark.parametrize("event", GATED)
def test_gated_events_fail_closed(
    fake_oxagen, hook_env: dict[str, str], event: str, mode: str
):
    env, timeout = break_the_check(mode, hook_env, fake_oxagen)

    outcome = handle_event(event_json(event), env, timeout_s=timeout)

    decision = json.loads(outcome.stdout)
    assert decision["action"] == "deny"
    assert decision["reason"].startswith("Oxagen could not check this step: ")
    assert outcome.stdout.count("\n") == 1
    assert outcome.exit_code == 1
    assert "Oxagen could not check this step" in outcome.stderr


@pytest.mark.parametrize("mode", FAILURES)
@pytest.mark.parametrize("event", OBSERVE_ONLY)
def test_observe_only_events_exit_0_with_the_reason_on_stderr_only(
    fake_oxagen, hook_env: dict[str, str], event: str, mode: str
):
    env, timeout = break_the_check(mode, hook_env, fake_oxagen)

    outcome = handle_event(event_json(event), env, timeout_s=timeout)

    assert outcome.stdout == ""
    assert outcome.exit_code == 0
    assert "Oxagen could not check this step" in outcome.stderr


def test_a_failed_check_names_the_cause(fake_oxagen, hook_env: dict[str, str]):
    fake_oxagen.answer("{}", exit_code=2, stderr="login expired")

    outcome = handle_event(event_json("PreToolUse"), hook_env)

    assert "exited with code 2: login expired" in json.loads(outcome.stdout)["reason"]


def test_a_failed_check_on_a_tool_call_leaves_no_id_behind(
    fake_oxagen, hook_env: dict[str, str]
):
    fake_oxagen.answer("this is not json")
    handle_event(event_json("PreToolUse"), hook_env)

    assert pending_ids(hook_env) == {}


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        '"PreToolUse"',
        "{}",
        '{"event": 7}',
        '{"event": "PreToolUse"}',
        '{"event": "PreToolUse", "tool": 5}',
        '{"event": "UserPromptSubmit", "prompt": ["x"]}',
    ],
)
def test_a_payload_stella_should_not_send_is_denied(
    fake_oxagen, hook_env: dict[str, str], raw: str
):
    outcome = handle_event(raw, hook_env)

    assert json.loads(outcome.stdout)["action"] == "deny"
    assert outcome.exit_code == 1
    assert fake_oxagen.calls() == []


@pytest.mark.parametrize(
    "raw",
    [
        '{"event": "PostToolUse"}',
        '{"event": "PostToolUse", "tool": 5}',
        '{"event": "Stop", "finalText": 9}',
    ],
)
def test_an_unreadable_observe_only_payload_is_logged_not_denied(
    fake_oxagen, hook_env: dict[str, str], raw: str
):
    outcome = handle_event(raw, hook_env)

    assert outcome.stdout == ""
    assert outcome.exit_code == 0
    assert outcome.stderr != ""
    assert fake_oxagen.calls() == []


def test_an_unexpected_error_fails_closed_on_a_gated_event(
    hook_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(hook_module, "run_oxagen_hook", explode)

    outcome = handle_event(event_json("PreToolUse"), hook_env)

    assert json.loads(outcome.stdout)["reason"].endswith("internal error (RuntimeError)")
    assert outcome.exit_code == 1
