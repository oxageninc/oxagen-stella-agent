"""Run the command in `OXAGEN_HOOK` and read its answer.

Oxagen sets `OXAGEN_HOOK` to the full hook command, for example
`/path/oxagen hook --enrollment tch_x --agent my-agent`. To check or record one
step, write the step as Claude-Code-shaped JSON to that command's stdin and read
one JSON object back. The command always exits 0 and prints `{}` when it has no
objection.

This module is the part to copy into your own agent. It starts the command
without a shell, bounds it with a timeout, and raises `OxagenHookError` for every
way the check can fail, so the caller decides whether to fail closed.
"""

import json
import shlex
import subprocess
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from oxagen_stella_agent.stella_format import OxagenAnswer

# Stella waits 60 seconds for a hook (see `settings.HOOK_TIMEOUT_MS`).
# Stay under it so the shim can answer before Stella gives up.
DEFAULT_TIMEOUT_S = 50.0

_STDERR_LIMIT = 200


class OxagenHookError(Exception):
    """The check could not complete. The message says why and carries no secrets."""


def run_oxagen_hook(
    command: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> OxagenAnswer:
    """Send `payload` to `command` and return Oxagen's answer.

    Empty stdout counts as `{}`. Anything else must be one JSON object.
    """
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise OxagenHookError(f"OXAGEN_HOOK is not a valid command line ({exc})") from exc
    if not argv:
        raise OxagenHookError("OXAGEN_HOOK is empty")

    try:
        completed = subprocess.run(
            argv,
            input=json.dumps(payload),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise OxagenHookError(f"the Oxagen hook timed out after {timeout_s:g} seconds") from exc
    except OSError as exc:
        reason = exc.strerror or str(exc)
        raise OxagenHookError(f"the Oxagen hook could not start {argv[0]} ({reason})") from exc

    if completed.returncode != 0:
        detail = _first_line(completed.stderr)
        suffix = f": {detail}" if detail else ""
        raise OxagenHookError(f"the Oxagen hook exited with code {completed.returncode}{suffix}")

    stdout = completed.stdout.strip()
    if not stdout:
        return OxagenAnswer()
    try:
        return OxagenAnswer.model_validate_json(stdout)
    except ValidationError as exc:
        raise OxagenHookError("the Oxagen hook answer is not a JSON object") from exc


def _first_line(text: str) -> str:
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped:
            return stripped[:_STDERR_LIMIT]
    return ""
