"""End-to-end tests of `python -m oxagen_stella_agent hook`, the way Stella runs it."""

import json
import subprocess
import sys

EVENT = json.dumps(
    {
        "event": "PreToolUse",
        "cwd": "/w",
        "tool": {"name": "bash", "input": {"command": "ls"}, "read_only": False},
    }
)


def run_shim(stdin: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "oxagen_stella_agent", "hook"],
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        env=env,
        timeout=60,
        check=False,
    )


def test_a_deny_from_oxagen_reaches_stella_on_stdout(fake_oxagen, hook_env, clean_env):
    fake_oxagen.answer(
        {
            "hookSpecificOutput": {
                "permissionDecision": "deny",
                "permissionDecisionReason": "Denied by rule no-push-main.",
            }
        }
    )

    result = run_shim(EVENT, clean_env(**hook_env))

    assert result.returncode == 0
    assert json.loads(result.stdout) == {"action": "deny", "reason": "Denied by rule no-push-main."}
    assert result.stderr == ""


def test_an_empty_answer_from_oxagen_allows(fake_oxagen, hook_env, clean_env):
    result = run_shim(EVENT, clean_env(**hook_env))

    assert result.returncode == 0
    assert json.loads(result.stdout) == {"action": "allow"}
    assert fake_oxagen.payloads()[0]["tool_name"] == "bash"


def test_session_start_text_is_the_only_thing_on_stdout(fake_oxagen, hook_env, clean_env):
    fake_oxagen.answer({"hookSpecificOutput": {"additionalContext": "Follow rule no-push-main."}})

    result = run_shim(json.dumps({"event": "SessionStart", "cwd": "/w"}), clean_env(**hook_env))

    assert result.returncode == 0
    assert result.stdout == "Follow rule no-push-main.\n"


def test_missing_oxagen_variables_deny_a_tool_call_with_exit_1(clean_env):
    result = run_shim(EVENT, clean_env())

    assert result.returncode == 1
    decision = json.loads(result.stdout)
    assert decision["action"] == "deny"
    assert "OXAGEN_HOOK and OXAGEN_SESSION_ID not set" in decision["reason"]


def test_missing_oxagen_variables_do_not_block_an_observe_only_event(clean_env):
    result = run_shim(json.dumps({"event": "Stop", "cwd": "/w"}), clean_env())

    assert result.returncode == 0
    assert result.stdout == ""
    assert "Oxagen could not check this step" in result.stderr


def test_non_ascii_text_survives_the_round_trip(fake_oxagen, hook_env, clean_env):
    event = json.dumps(
        {"event": "UserPromptSubmit", "cwd": "/w", "prompt": "corrige el fallo éñ \U0001f680"},
        ensure_ascii=False,
    )

    result = run_shim(event, clean_env(**hook_env))

    assert result.returncode == 0
    assert fake_oxagen.payloads()[0]["prompt"] == "corrige el fallo éñ \U0001f680"
