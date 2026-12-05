"""Build the Stella settings file that wires Stella's hooks to this package.

Stella reads one managed settings file named by `STELLA_MANAGED_SETTINGS`. The
runner writes a temporary one that registers the hook shim for every event, and
starts Stella with that variable set. When the caller already set
`STELLA_MANAGED_SETTINGS`, the runner loads that file and adds its entries to a
copy, so the caller's own hooks keep running.

Stella refuses a managed settings file that is a link, is owned by someone else,
or is writable by a group or others. `write_settings` creates the file with
mode 0600 for that reason.
"""

import json
import os
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from oxagen_stella_agent.hook import HOOK_EVENTS

# Stella's own limit for one hook. The shim stops its Oxagen call earlier
# (see `oxagen_hook.DEFAULT_TIMEOUT_S`) so it can still answer.
HOOK_TIMEOUT_MS = 60_000


class SettingsError(Exception):
    """The settings file the caller named cannot be used."""


class ManagedSettings(BaseModel):
    """A Stella settings file. Only `hooks` matters here. Other keys pass through."""

    model_config = ConfigDict(extra="allow")

    hooks: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


def hook_command() -> str:
    """The shell-quoted command Stella runs for each event."""
    return shlex.join([sys.executable, "-m", "oxagen_stella_agent", "hook"])


def hook_settings(command: str | None = None) -> dict[str, Any]:
    """Settings that register `command` for every hook event."""
    hook = {
        "type": "command",
        "command": command or hook_command(),
        "timeoutMs": HOOK_TIMEOUT_MS,
    }
    entry = {"matcher": "*", "hooks": [hook]}
    return {"hooks": {event: [entry] for event in HOOK_EVENTS}}


def load_settings(path: str) -> dict[str, Any]:
    """Read and validate the caller's settings file. Raises `SettingsError`."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise SettingsError(
            f"STELLA_MANAGED_SETTINGS names {path}, which cannot be read ({exc.strerror or exc})"
        ) from exc
    try:
        settings = ManagedSettings.model_validate_json(raw)
    except ValidationError as exc:
        raise SettingsError(
            f"STELLA_MANAGED_SETTINGS names {path}, which is not a Stella settings file "
            f"({exc.error_count()} errors)"
        ) from exc
    return settings.model_dump(mode="json", by_alias=True, exclude_unset=True)


def merge_settings(existing: dict[str, Any] | None, ours: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `existing` with `ours` added. Matchers for one event concatenate.

    The caller's entries come first, so their hooks run before ours. Neither input
    changes. Keys other than `hooks` come from `existing` untouched.
    """
    merged: dict[str, Any] = json.loads(json.dumps(existing or {}))
    hooks: dict[str, list[dict[str, Any]]] = merged.setdefault("hooks", {})
    for event, entries in ours.get("hooks", {}).items():
        hooks[event] = [*hooks.get(event, []), *json.loads(json.dumps(entries))]
    return merged


def write_settings(settings: dict[str, Any], directory: str | None = None) -> Path:
    """Write `settings` to a new private file and return its path. The caller deletes it."""
    fd, name = tempfile.mkstemp(
        prefix="oxagen-stella-settings-",
        suffix=".json",
        dir=directory,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(settings, handle, indent=2)
            handle.write("\n")
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)


def build_settings_file(
    existing_path: str | None,
    command: str | None = None,
    directory: str | None = None,
) -> Path:
    """Write the settings file for one run, merged with the caller's file when there is one."""
    existing = load_settings(existing_path) if existing_path else None
    merged = merge_settings(existing, hook_settings(command))
    return write_settings(merged, directory)
