"""Tests for the Stella settings file that wires Stella's hooks to this package."""

import copy
import json
import shlex
import sys
from pathlib import Path

import pytest

from oxagen_stella_agent.hook import HOOK_EVENTS
from oxagen_stella_agent.settings import (
    HOOK_TIMEOUT_MS,
    SettingsError,
    build_settings_file,
    hook_command,
    hook_settings,
    load_settings,
    merge_settings,
    write_settings,
)

COMMAND = "/usr/bin/python3 -m oxagen_stella_agent hook"


def entry(command: str) -> dict:
    return {"matcher": "*", "hooks": [{"type": "command", "command": command, "timeoutMs": 1000}]}


def test_the_hook_command_runs_this_python_with_the_hook_subcommand():
    assert shlex.split(hook_command()) == [sys.executable, "-m", "oxagen_stella_agent", "hook"]


def test_a_python_path_with_spaces_stays_one_argument(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "executable", "/Applications/My Python/bin/python3")

    assert shlex.split(hook_command())[0] == "/Applications/My Python/bin/python3"


def test_hook_settings_register_the_command_for_every_event():
    settings = hook_settings(COMMAND)

    assert set(settings["hooks"]) == {
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "Stop",
        "SubagentStart",
        "SubagentStop",
    }
    assert set(settings["hooks"]) == set(HOOK_EVENTS)
    for entries in settings["hooks"].values():
        assert entries == [
            {
                "matcher": "*",
                "hooks": [{"type": "command", "command": COMMAND, "timeoutMs": HOOK_TIMEOUT_MS}],
            }
        ]


def test_hook_settings_default_to_the_hook_command():
    settings = hook_settings()

    assert settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"] == hook_command()


def test_merging_into_nothing_gives_our_hooks():
    assert merge_settings(None, hook_settings(COMMAND)) == hook_settings(COMMAND)


def test_merging_keeps_the_callers_matchers_first_and_adds_ours():
    theirs = {"hooks": {"PreToolUse": [entry("/their/audit.sh")]}}

    merged = merge_settings(theirs, hook_settings(COMMAND))

    commands = [item["hooks"][0]["command"] for item in merged["hooks"]["PreToolUse"]]
    assert commands == ["/their/audit.sh", COMMAND]


def test_merging_keeps_events_the_caller_registered_that_we_do_not():
    theirs = {"hooks": {"PreCompact": [entry("/their/compact.sh")]}}

    merged = merge_settings(theirs, hook_settings(COMMAND))

    assert merged["hooks"]["PreCompact"] == [entry("/their/compact.sh")]
    assert "PreToolUse" in merged["hooks"]


def test_merging_keeps_settings_other_than_hooks():
    theirs = {"hooks": {}, "model": "anthropic/claude", "permissions": {"allow": ["read"]}}

    merged = merge_settings(theirs, hook_settings(COMMAND))

    assert merged["model"] == "anthropic/claude"
    assert merged["permissions"] == {"allow": ["read"]}


def test_merging_does_not_change_its_inputs():
    theirs = {"hooks": {"PreToolUse": [entry("/their/audit.sh")]}}
    ours = hook_settings(COMMAND)
    theirs_before, ours_before = copy.deepcopy(theirs), copy.deepcopy(ours)

    merged = merge_settings(theirs, ours)
    merged["hooks"]["PreToolUse"][0]["matcher"] = "changed"

    assert theirs == theirs_before
    assert ours == ours_before


def test_write_settings_makes_a_private_file_with_the_settings(tmp_path: Path):
    path = write_settings({"hooks": {}}, str(tmp_path))

    assert path.parent == tmp_path
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text()) == {"hooks": {}}


def test_write_settings_makes_a_new_file_each_time(tmp_path: Path):
    assert write_settings({}, str(tmp_path)) != write_settings({}, str(tmp_path))


def test_load_settings_reads_hooks_and_keeps_other_keys(tmp_path: Path):
    source = tmp_path / "theirs.json"
    source.write_text(json.dumps({"hooks": {"Stop": [entry("/x")]}, "model": "m"}))

    assert load_settings(str(source)) == {"hooks": {"Stop": [entry("/x")]}, "model": "m"}


def test_load_settings_does_not_invent_a_hooks_key(tmp_path: Path):
    source = tmp_path / "theirs.json"
    source.write_text('{"model": "m"}')

    assert load_settings(str(source)) == {"model": "m"}


def test_load_settings_rejects_a_missing_file(tmp_path: Path):
    with pytest.raises(SettingsError, match="cannot be read"):
        load_settings(str(tmp_path / "missing.json"))


@pytest.mark.parametrize(
    "text", ["not json", "[]", "null", '{"hooks": []}', '{"hooks": {"Stop": 1}}']
)
def test_load_settings_rejects_a_file_that_is_not_stella_settings(tmp_path: Path, text: str):
    source = tmp_path / "theirs.json"
    source.write_text(text)

    with pytest.raises(SettingsError, match="not a Stella settings file"):
        load_settings(str(source))


def test_build_settings_file_without_a_caller_file_holds_only_our_hooks(tmp_path: Path):
    path = build_settings_file(None, COMMAND, str(tmp_path))

    assert json.loads(path.read_text()) == hook_settings(COMMAND)


def test_build_settings_file_merges_the_callers_file(tmp_path: Path):
    source = tmp_path / "theirs.json"
    theirs = {"hooks": {"PreToolUse": [entry("/their/audit.sh")]}, "model": "m"}
    source.write_text(json.dumps(theirs))

    path = build_settings_file(str(source), COMMAND, str(tmp_path))

    written = json.loads(path.read_text())
    assert written["model"] == "m"
    assert len(written["hooks"]["PreToolUse"]) == 2
    assert path != source
    assert json.loads(source.read_text())["hooks"] == {"PreToolUse": [entry("/their/audit.sh")]}
