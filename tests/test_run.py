"""Tests for the run subcommand, with a fake `stella` binary."""

import io
import json
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from oxagen_stella_agent.run import (
    PreflightError,
    RunOptions,
    exit_code_of,
    resolve_stella,
    run_agent,
)
from oxagen_stella_agent.settings import hook_command

OK_STREAM = [
    {"type": "text_delta", "delta": "Do"},
    {"type": "tool_start", "call": {"call_id": "c1", "name": "bash"}},
    {"type": "tool_result", "call_id": "c1", "output": {"ok": {}}, "duration_ms": 3},
    {"type": "text", "text": "Done."},
    {"type": "turn_complete", "model": "anthropic/claude-x", "cost_usd": 0.01},
    {"type": "run_complete", "model": "anthropic/claude-x", "cost_usd": 0.0123},
]
OXAGEN_ENV = {
    "OXAGEN_AGENT": "stella-py",
    "OXAGEN_SESSION_ID": "sess-1",
    "OXAGEN_HOOK": "/usr/local/bin/oxagen hook --enrollment tch_x --agent stella-py",
}
PROMPT = "add a test for parse_date"


@dataclass
class Result:
    code: int
    stdout: str
    stderr: str


def run(
    fake_stella,
    *,
    options: RunOptions | None = None,
    prompt: str = PROMPT,
    stream: list | None = None,
    exit_code: int = 0,
    version: str | None = None,
    oxagen: bool = True,
    env_extra: dict[str, str] | None = None,
) -> Result:
    """Run `run_agent` against the fake stella and collect what it wrote."""
    stdout, stderr = io.StringIO(), io.StringIO()
    env = {
        **(OXAGEN_ENV if oxagen else {}),
        **fake_stella.env(
            lines=OK_STREAM if stream is None else stream,
            exit_code=exit_code,
            version=version,
        ),
        **(env_extra or {}),
    }
    chosen = options or RunOptions(stella=str(fake_stella.launcher))
    code = run_agent(chosen, prompt, env, stdout, stderr)
    return Result(code, stdout.getvalue(), stderr.getvalue())


def hook_command_of(entry: dict) -> str:
    return entry["hooks"][0]["command"]


# --- A normal run ----------------------------------------------------------------


def test_a_run_writes_the_final_text_to_stdout_and_a_summary_to_stderr(fake_stella):
    result = run(fake_stella)

    assert result.code == 0
    assert result.stdout == "Done.\n"
    assert "model=anthropic/claude-x" in result.stderr
    assert "cost_usd=0.0123" in result.stderr
    assert "tool_calls=1" in result.stderr


def test_a_run_with_a_run_id_names_the_command_that_shows_it(fake_stella):
    result = run(fake_stella, env_extra={"OXAGEN_RUN_ID": "run_123"})

    assert "oxagen run show run_123" in result.stderr


def test_a_run_without_a_run_id_names_no_run(fake_stella):
    result = run(fake_stella)

    assert "oxagen run show" not in result.stderr


def test_stella_gets_the_prompt_on_stdin_and_the_stream_json_flags(fake_stella):
    run(fake_stella)

    seen = fake_stella.recorded()
    assert seen["argv"] == ["run", "-", "--output-format", "stream-json"]
    assert seen["stdin"] == PROMPT
    assert seen["env"]["STELLA_DISABLE_REFLECTION"] == "1"


def test_stella_inherits_the_oxagen_variables(fake_stella):
    run(fake_stella)

    env = fake_stella.recorded()["env"]
    assert env["OXAGEN_AGENT"] == "stella-py"
    assert env["OXAGEN_SESSION_ID"] == "sess-1"
    assert env["OXAGEN_HOOK"] == OXAGEN_ENV["OXAGEN_HOOK"]


def test_model_and_spend_limit_become_stella_flags(fake_stella):
    options = RunOptions(
        stella=str(fake_stella.launcher), model="openai/gpt-5.5", spend_limit=2.5
    )

    run(fake_stella, options=options)

    argv = fake_stella.recorded()["argv"]
    assert argv[-4:] == ["--model", "openai/gpt-5.5", "--spend-limit", "2.5"]


def test_cwd_is_where_stella_runs(fake_stella, tmp_path: Path):
    work = tmp_path / "work"
    work.mkdir()

    run(fake_stella, options=RunOptions(stella=str(fake_stella.launcher), cwd=str(work)))

    assert Path(fake_stella.recorded()["cwd"]).resolve() == work.resolve()


def test_a_cwd_that_is_not_a_directory_is_a_usage_error(fake_stella, tmp_path: Path):
    options = RunOptions(stella=str(fake_stella.launcher), cwd=str(tmp_path / "missing"))

    result = run(fake_stella, options=options)

    assert result.code == 2
    assert "is not a directory" in result.stderr
    assert not fake_stella.was_run


def test_text_deltas_do_not_reach_stdout_once_the_full_text_arrives(fake_stella):
    stream = [
        {"type": "text_delta", "delta": "Hel"},
        {"type": "text_delta", "delta": "Hel"},
        {"type": "text", "text": "Hello."},
        {"type": "run_complete", "model": "m", "cost_usd": 0},
    ]

    assert run(fake_stella, stream=stream).stdout == "Hello.\n"


def test_a_run_with_only_deltas_writes_them(fake_stella):
    stream = [
        {"type": "text_delta", "delta": "Hel"},
        {"type": "text_delta", "delta": "lo."},
        {"type": "run_complete", "model": "m", "cost_usd": 0},
    ]

    assert run(fake_stella, stream=stream).stdout == "Hello.\n"


def test_unknown_event_types_and_malformed_lines_are_ignored(fake_stella):
    stream = ["this is not json", {"type": "step_usage", "tokens": 4}, "", *OK_STREAM]

    result = run(fake_stella, stream=stream)

    assert result.code == 0
    assert result.stdout == "Done.\n"
    assert "ignored" not in result.stderr


def test_verbose_logs_what_it_ignores(fake_stella):
    stream = ["this is not json", {"type": "step_usage", "tokens": 4}, *OK_STREAM]
    options = RunOptions(stella=str(fake_stella.launcher), verbose=True)

    result = run(fake_stella, options=options, stream=stream)

    assert result.code == 0
    assert "ignored a bad line" in result.stderr
    assert "this is not json" in result.stderr
    assert "unknown event type 'step_usage'" in result.stderr


# --- Failures --------------------------------------------------------------------


def test_the_preflight_error_envelope_is_reported(fake_stella):
    envelope = {"schema_version": 1, "status": "error", "text": None, "reason": "no API key"}

    result = run(fake_stella, stream=[envelope], exit_code=1)

    assert result.code == 1
    assert "no API key" in result.stderr
    assert result.stdout == ""


def test_an_error_event_is_reported_and_stellas_exit_code_wins(fake_stella):
    stream = [{"type": "error", "message": "rate limited", "retryable": False}]

    result = run(fake_stella, stream=stream, exit_code=1)

    assert result.code == 1
    assert "stella error: rate limited" in result.stderr


@pytest.mark.parametrize("code", [1, 3, 130, 143])
def test_stellas_exit_code_is_the_runners_exit_code(fake_stella, code: int):
    assert run(fake_stella, exit_code=code).code == code


def test_exit_0_without_run_complete_is_a_failure(fake_stella):
    stream = [{"type": "text", "text": "Half an answer."}]

    result = run(fake_stella, stream=stream, exit_code=0)

    assert result.code == 1
    assert "never sent run_complete" in result.stderr
    assert result.stdout == "Half an answer.\n"


@pytest.mark.parametrize(
    ("returncode", "expected"), [(0, 0), (1, 1), (3, 3), (-2, 130), (-15, 143)]
)
def test_a_signal_death_becomes_128_plus_the_signal(returncode: int, expected: int):
    assert exit_code_of(returncode) == expected


# --- Preflight -------------------------------------------------------------------


def test_an_empty_prompt_is_a_usage_error_and_stella_never_starts(fake_stella):
    result = run(fake_stella, prompt="  \n\t")

    assert result.code == 2
    assert "prompt" in result.stderr
    assert not fake_stella.was_run


def test_a_missing_stella_says_how_to_install_it(fake_stella, tmp_path: Path):
    empty = tmp_path / "empty-bin"
    empty.mkdir()

    result = run(fake_stella, options=RunOptions(), env_extra={"PATH": str(empty)})

    assert result.code == 2
    assert "Cannot find the stella command" in result.stderr
    assert "brew install oxageninc/stella/stella" in result.stderr


def test_the_atari_emulator_is_not_mistaken_for_the_agent(fake_stella):
    result = run(fake_stella, version="Stella 7.0\n")

    assert result.code == 2
    assert "not the Stella coding agent" in result.stderr
    assert "Atari" in result.stderr
    assert "brew install oxageninc/stella/stella" in result.stderr
    assert not fake_stella.was_run


def test_a_stella_that_prints_no_version_is_rejected(fake_stella):
    result = run(fake_stella, version="")

    assert result.code == 2
    assert "printed 'nothing'" in result.stderr


def test_a_stella_that_cannot_start_is_rejected(fake_stella, tmp_path: Path):
    options = RunOptions(stella=str(tmp_path / "no-such-stella"))

    result = run(fake_stella, options=options)

    assert result.code == 2
    assert "Cannot run" in result.stderr


def test_stella_is_found_on_path(fake_stella):
    result = run(
        fake_stella, options=RunOptions(), env_extra={"PATH": str(fake_stella.bin_dir)}
    )

    assert result.code == 0
    assert fake_stella.was_run


def test_stella_bin_names_the_binary(fake_stella, tmp_path: Path):
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    env = {"PATH": str(empty), "STELLA_BIN": str(fake_stella.launcher)}

    assert run(fake_stella, options=RunOptions(), env_extra=env).code == 0


def test_the_stella_option_beats_stella_bin(fake_stella):
    options = RunOptions(stella=str(fake_stella.launcher))

    result = run(fake_stella, options=options, env_extra={"STELLA_BIN": "/nonexistent/stella"})

    assert result.code == 0


def test_resolve_stella_returns_the_checked_path(fake_stella):
    assert resolve_stella(str(fake_stella.launcher), {}) == str(fake_stella.launcher)


def test_resolve_stella_raises_when_the_binary_is_missing(tmp_path: Path):
    with pytest.raises(PreflightError, match="brew install oxageninc/stella/stella"):
        resolve_stella(None, {"PATH": str(tmp_path)})


# --- Hooks and settings ----------------------------------------------------------


def test_stellas_hooks_point_at_the_hook_shim_for_every_event(fake_stella, private_tempdir: Path):
    run(fake_stella)

    seen = fake_stella.recorded()
    hooks = seen["settings"]["hooks"]
    assert set(hooks) == {
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "Stop",
        "SubagentStart",
        "SubagentStop",
    }
    for entries in hooks.values():
        assert [hook_command_of(entry) for entry in entries] == [hook_command()]
        assert entries[0]["matcher"] == "*"
        assert entries[0]["hooks"][0]["timeoutMs"] == 60000
    assert seen["settings_mode"] == "0o600"


def test_the_settings_file_is_deleted_after_a_successful_run(fake_stella, private_tempdir: Path):
    run(fake_stella)

    path = fake_stella.recorded()["env"]["STELLA_MANAGED_SETTINGS"]
    assert path.startswith(str(private_tempdir))
    assert not Path(path).exists()
    assert list(private_tempdir.iterdir()) == []


def test_the_settings_file_is_deleted_after_a_failed_run(fake_stella, private_tempdir: Path):
    result = run(fake_stella, exit_code=1)

    assert result.code == 1
    assert list(private_tempdir.iterdir()) == []


def test_a_callers_settings_file_is_merged_into_a_copy(fake_stella, tmp_path: Path):
    theirs = tmp_path / "theirs.json"
    original = {
        "model": "anthropic/claude-x",
        "hooks": {
            "PreToolUse": [
                {"matcher": "bash", "hooks": [{"type": "command", "command": "/their/audit.sh"}]}
            ]
        },
    }
    theirs.write_text(json.dumps(original))

    run(fake_stella, env_extra={"STELLA_MANAGED_SETTINGS": str(theirs)})

    seen = fake_stella.recorded()
    assert seen["env"]["STELLA_MANAGED_SETTINGS"] != str(theirs)
    assert seen["settings"]["model"] == "anthropic/claude-x"
    pre_tool_use = seen["settings"]["hooks"]["PreToolUse"]
    assert [hook_command_of(entry) for entry in pre_tool_use] == ["/their/audit.sh", hook_command()]
    assert "Stop" in seen["settings"]["hooks"]
    assert json.loads(theirs.read_text()) == original


def test_a_callers_settings_file_that_cannot_be_used_stops_the_run(fake_stella, tmp_path: Path):
    theirs = tmp_path / "theirs.json"
    theirs.write_text("not json")

    result = run(fake_stella, env_extra={"STELLA_MANAGED_SETTINGS": str(theirs)})

    assert result.code == 2
    assert "STELLA_MANAGED_SETTINGS" in result.stderr
    assert not fake_stella.was_run


def test_without_oxagen_the_run_warns_and_starts_stella_without_hooks(fake_stella):
    result = run(fake_stella, oxagen=False)

    assert result.code == 0
    assert "OXAGEN_HOOK is not set" in result.stderr
    assert "will not check or record steps" in result.stderr
    seen = fake_stella.recorded()
    assert seen["settings"] is None
    assert seen["env"]["STELLA_MANAGED_SETTINGS"] is None


def test_without_oxagen_a_callers_settings_file_is_left_alone(fake_stella, tmp_path: Path):
    theirs = tmp_path / "theirs.json"
    theirs.write_text('{"model": "m"}')

    run(fake_stella, oxagen=False, env_extra={"STELLA_MANAGED_SETTINGS": str(theirs)})

    seen = fake_stella.recorded()
    assert seen["env"]["STELLA_MANAGED_SETTINGS"] == str(theirs)
    assert seen["settings"] == {"model": "m"}


def test_a_hook_without_a_session_id_is_a_usage_error(fake_stella):
    env = {"OXAGEN_HOOK": OXAGEN_ENV["OXAGEN_HOOK"]}

    result = run(fake_stella, oxagen=False, env_extra=env)

    assert result.code == 2
    assert "OXAGEN_SESSION_ID" in result.stderr
    assert not fake_stella.was_run


# --- The installed command -------------------------------------------------------


def command_env(clean_env, fake_stella, tmp_path: Path, **extra: str) -> dict[str, str]:
    private = tmp_path / "child-tmp"
    private.mkdir(exist_ok=True)
    return clean_env(TMPDIR=str(private), **OXAGEN_ENV, **fake_stella.env(lines=OK_STREAM), **extra)


def run_command(args: list[str], stdin: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "oxagen_stella_agent", "run", *args],
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        env=env,
        timeout=60,
        check=False,
    )


def test_the_command_reads_the_prompt_from_stdin_and_prints_the_text(
    fake_stella, clean_env, tmp_path: Path
):
    env = command_env(clean_env, fake_stella, tmp_path)

    result = run_command(["--stella", str(fake_stella.launcher), "--model", "m/x"], PROMPT, env)

    assert result.returncode == 0
    assert result.stdout == "Done.\n"
    assert fake_stella.recorded()["stdin"] == PROMPT
    assert fake_stella.recorded()["argv"][-2:] == ["--model", "m/x"]


def test_the_command_rejects_an_empty_prompt(fake_stella, clean_env, tmp_path: Path):
    env = command_env(clean_env, fake_stella, tmp_path)

    result = run_command(["--stella", str(fake_stella.launcher)], "", env)

    assert result.returncode == 2
    assert not fake_stella.was_run


@pytest.mark.parametrize("value", ["0", "-1", "lots"])
def test_the_command_rejects_a_spend_limit_that_is_not_a_positive_number(
    fake_stella, clean_env, tmp_path: Path, value: str
):
    env = command_env(clean_env, fake_stella, tmp_path)

    result = run_command(["--spend-limit", value], PROMPT, env)

    assert result.returncode == 2
    assert "spend" in result.stderr.lower() or "not a number" in result.stderr
    assert not fake_stella.was_run


# --- Signals ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sent", "expected"), [(signal.SIGTERM, 143), (signal.SIGINT, 130)]
)
def test_a_signal_is_forwarded_to_stella_and_the_runner_waits_for_it(
    fake_stella, clean_env, tmp_path: Path, sent: signal.Signals, expected: int
):
    ready = tmp_path / "ready"
    caught = tmp_path / "caught"
    env = command_env(
        clean_env,
        fake_stella,
        tmp_path,
        FAKE_STELLA_WAIT_FOR_SIGNAL="1",
        FAKE_STELLA_READY_FILE=str(ready),
        FAKE_STELLA_SIGNAL_FILE=str(caught),
    )
    runner = subprocess.Popen(
        [sys.executable, "-m", "oxagen_stella_agent", "run", "--stella", str(fake_stella.launcher)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        assert runner.stdin is not None
        runner.stdin.write(PROMPT.encode())
        runner.stdin.close()
        deadline = time.monotonic() + 30
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists(), "the fake stella never started waiting"

        runner.send_signal(sent)
        runner.wait(timeout=30)
    finally:
        if runner.poll() is None:
            runner.kill()
            runner.wait()
        for stream in (runner.stdout, runner.stderr):
            if stream is not None:
                stream.close()

    assert runner.returncode == expected
    assert caught.read_text() == str(int(sent))
