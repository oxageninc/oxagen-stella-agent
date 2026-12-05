"""Tests for running the OXAGEN_HOOK command."""

import shlex
from pathlib import Path

import pytest

from oxagen_stella_agent.oxagen_hook import OxagenHookError, run_oxagen_hook

PAYLOAD = {
    "session_id": "sess-1",
    "hook_event_name": "PreToolUse",
    "cwd": "/w",
    "tool_name": "bash",
    "tool_input": {"command": "ls"},
    "tool_use_id": "toolu_1",
}


def test_sends_the_payload_on_stdin_and_reads_the_answer(fake_oxagen):
    fake_oxagen.answer(
        {"hookSpecificOutput": {"permissionDecision": "deny", "permissionDecisionReason": "No."}}
    )

    answer = run_oxagen_hook(fake_oxagen.command, PAYLOAD)

    assert answer.hook_specific_output is not None
    assert answer.hook_specific_output.permission_decision == "deny"
    assert answer.hook_specific_output.permission_decision_reason == "No."
    assert fake_oxagen.payloads() == [PAYLOAD]


def test_passes_the_arguments_in_the_command_through(fake_oxagen):
    run_oxagen_hook(fake_oxagen.command, PAYLOAD)

    assert fake_oxagen.calls()[0]["argv"] == [
        "hook",
        "--enrollment",
        "tch_test",
        "--agent",
        "stella-py",
    ]


def test_an_empty_object_is_no_objection(fake_oxagen):
    answer = run_oxagen_hook(fake_oxagen.command, PAYLOAD)

    assert answer.decision is None
    assert answer.hook_specific_output is None


def test_empty_stdout_counts_as_no_objection(fake_oxagen):
    fake_oxagen.answer("")

    assert run_oxagen_hook(fake_oxagen.command, PAYLOAD).decision is None


def test_members_it_does_not_know_are_ignored(fake_oxagen):
    fake_oxagen.answer({"decision": "block", "reason": "No.", "somethingNew": [1, 2]})

    assert run_oxagen_hook(fake_oxagen.command, PAYLOAD).decision == "block"


def test_runs_the_command_without_a_shell(fake_oxagen, tmp_path: Path):
    marker = tmp_path / "shell-ran"
    command = f"{fake_oxagen.command} ; touch {shlex.quote(str(marker))}"

    run_oxagen_hook(command, PAYLOAD)

    assert not marker.exists()
    assert ";" in fake_oxagen.calls()[0]["argv"]


def test_a_non_zero_exit_is_an_error_with_the_first_line_of_stderr(fake_oxagen):
    fake_oxagen.answer("{}", exit_code=3, stderr="\nlogin expired\nsecond line")

    with pytest.raises(OxagenHookError) as error:
        run_oxagen_hook(fake_oxagen.command, PAYLOAD)

    assert "exited with code 3" in str(error.value)
    assert "login expired" in str(error.value)
    assert "second line" not in str(error.value)


@pytest.mark.parametrize("stdout", ["not json", "[]", '"deny"', "42", '{"decision": 5}'])
def test_an_answer_that_is_not_a_hook_object_is_an_error(fake_oxagen, stdout: str):
    fake_oxagen.answer(stdout)

    with pytest.raises(OxagenHookError, match="not a JSON object"):
        run_oxagen_hook(fake_oxagen.command, PAYLOAD)


def test_a_slow_command_times_out(fake_oxagen):
    fake_oxagen.answer(sleep=5)

    with pytest.raises(OxagenHookError, match="timed out after 0.5 seconds"):
        run_oxagen_hook(fake_oxagen.command, PAYLOAD, timeout_s=0.5)


def test_a_command_that_cannot_start_is_an_error():
    with pytest.raises(OxagenHookError, match="could not start /nonexistent/oxagen"):
        run_oxagen_hook("/nonexistent/oxagen hook --agent x", PAYLOAD)


def test_a_command_that_is_not_executable_is_an_error(tmp_path: Path):
    plain_file = tmp_path / "oxagen"
    plain_file.write_text("not a program", encoding="utf-8")

    with pytest.raises(OxagenHookError, match="could not start"):
        run_oxagen_hook(str(plain_file), PAYLOAD)


def test_a_command_with_broken_quoting_is_an_error():
    with pytest.raises(OxagenHookError, match="not a valid command line"):
        run_oxagen_hook("oxagen hook --agent 'unterminated", PAYLOAD)


def test_an_empty_command_is_an_error():
    with pytest.raises(OxagenHookError, match="empty"):
        run_oxagen_hook("   ", PAYLOAD)
