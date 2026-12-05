"""The `run` subcommand: run one task in Stella under Oxagen.

Oxagen starts this process with `OXAGEN_AGENT`, `OXAGEN_SESSION_ID`, and `OXAGEN_HOOK`
in its environment (and usually `OXAGEN_RUN_ID`). The runner reads the prompt from
stdin, starts `stella run - --output-format stream-json` with Stella's hooks wired to
this package's hook shim, and writes Stella's final text to stdout.
"""

import contextlib
import re
import shutil
import signal
import subprocess
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import IO, Any, Self, TextIO

from oxagen_stella_agent.settings import SettingsError, build_settings_file
from oxagen_stella_agent.stream import (
    ErrorEvent,
    RunSummary,
    StreamAccumulator,
    StreamLineError,
    UnknownEvent,
    parse_line,
)

EXIT_USAGE = 2
EXIT_FAILURE = 1

INSTALL_HINT = "Install the Stella coding agent with `brew install oxageninc/stella/stella`."

_VERSION_LINE = re.compile(r"^stella v?\d+\.\d+\.\d+")
_VERSION_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class RunOptions:
    cwd: str | None = None
    model: str | None = None
    spend_limit: float | None = None
    stella: str | None = None
    verbose: bool = False


class PreflightError(Exception):
    """The run cannot start. The message says what to fix."""


def resolve_stella(explicit: str | None, env: Mapping[str, str]) -> str:
    """Find the Stella binary and check that it is the coding agent. Raises `PreflightError`."""
    binary = explicit or env.get("STELLA_BIN") or shutil.which("stella", path=env.get("PATH"))
    if not binary:
        raise PreflightError(
            f"Cannot find the stella command. {INSTALL_HINT} "
            "Or pass --stella PATH, or set STELLA_BIN."
        )
    try:
        completed = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            env=dict(env),
            timeout=_VERSION_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PreflightError(
            f"{binary} --version did not finish in {_VERSION_TIMEOUT_S:g} seconds, "
            f"so it is not the Stella coding agent. {INSTALL_HINT}"
        ) from exc
    except OSError as exc:
        raise PreflightError(
            f"Cannot run {binary} ({exc.strerror or exc}). "
            "Pass --stella PATH or set STELLA_BIN to the Stella coding agent."
        ) from exc
    first_line = completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else ""
    if completed.returncode != 0 or not _VERSION_LINE.match(first_line):
        shown = first_line[:80] or "nothing"
        raise PreflightError(
            f"{binary} is not the Stella coding agent (--version printed {shown!r}). "
            "Homebrew's own `stella` is an Atari emulator. " + INSTALL_HINT
        )
    return binary


def build_command(stella: str, options: RunOptions) -> list[str]:
    command = [stella, "run", "-", "--output-format", "stream-json"]
    if options.model:
        command += ["--model", options.model]
    if options.spend_limit is not None:
        command += ["--spend-limit", str(options.spend_limit)]
    return command


def exit_code_of(returncode: int) -> int:
    """Turn a `Popen` return code into a shell exit code. A signal N becomes 128 + N."""
    return 128 - returncode if returncode < 0 else returncode


class _SignalForwarder:
    """Forward SIGINT and SIGTERM to the Stella child, then keep waiting for it."""

    _SIGNALS = (signal.SIGINT, signal.SIGTERM)

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self._proc = proc
        self._previous: dict[int, Any] = {}
        self.received: int | None = None

    def __enter__(self) -> Self:
        if threading.current_thread() is threading.main_thread():
            for signum in self._SIGNALS:
                self._previous[signum] = signal.signal(signum, self._handle)
        return self

    def __exit__(self, *_exc: object) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)

    def _handle(self, signum: int, _frame: FrameType | None) -> None:
        self.received = signum
        with contextlib.suppress(OSError):
            self._proc.send_signal(signum)


def _feed_stdin(stream: IO[str], prompt: str) -> None:
    """Write the prompt and close stdin. A child that exits early breaks the pipe, which is fine."""
    try:
        stream.write(prompt)
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            stream.close()


def _read_events(proc: subprocess.Popen[str], options: RunOptions, stderr: TextIO) -> RunSummary:
    accumulator = StreamAccumulator()
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.strip()
        if not line:
            continue
        try:
            event = parse_line(line)
        except StreamLineError as exc:
            if options.verbose:
                stderr.write(f"oxagen-stella-agent: ignored a bad line ({exc}): {line[:120]}\n")
            continue
        if isinstance(event, UnknownEvent):
            if options.verbose:
                stderr.write(f"oxagen-stella-agent: ignored an unknown event type {event.type!r}\n")
            continue
        if isinstance(event, ErrorEvent):
            suffix = " (retryable)" if event.retryable else ""
            stderr.write(f"stella error: {event.message}{suffix}\n")
        accumulator.feed(event)
    return accumulator.result()


def run_agent(
    options: RunOptions,
    prompt: str,
    env: Mapping[str, str],
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Run one task and return the exit code. Writes the final text to `stdout`."""
    if not prompt.strip():
        stderr.write("oxagen-stella-agent: the prompt on stdin is empty. Pipe the task to run.\n")
        return EXIT_USAGE
    try:
        stella = resolve_stella(options.stella, env)
        if options.cwd is not None and not Path(options.cwd).is_dir():
            raise PreflightError(f"--cwd {options.cwd} is not a directory.")
        hook = env.get("OXAGEN_HOOK", "").strip()
        if hook and not env.get("OXAGEN_SESSION_ID", "").strip():
            raise PreflightError(
                "OXAGEN_HOOK is set but OXAGEN_SESSION_ID is not, so every step would be denied."
            )
        child_env = dict(env)
        child_env["STELLA_DISABLE_REFLECTION"] = "1"
        settings_path: Path | None = None
        if hook:
            settings_path = build_settings_file(env.get("STELLA_MANAGED_SETTINGS") or None)
            child_env["STELLA_MANAGED_SETTINGS"] = str(settings_path)
    except (PreflightError, SettingsError) as exc:
        stderr.write(f"oxagen-stella-agent: {exc}\n")
        return EXIT_USAGE

    if not hook:
        stderr.write(
            "oxagen-stella-agent: warning: OXAGEN_HOOK is not set, so Oxagen will not check or "
            "record steps. Start this command with `oxagen agent run` or `oxagen agent enroll`.\n"
        )

    try:
        code = _run_child(options, prompt, stella, child_env, stdout, stderr)
        run_id = env.get("OXAGEN_RUN_ID", "").strip()
        if run_id:
            stderr.write(f"oxagen-stella-agent: show the run with `oxagen run show {run_id}`\n")
        return code
    finally:
        if settings_path is not None:
            settings_path.unlink(missing_ok=True)


def _run_child(
    options: RunOptions,
    prompt: str,
    stella: str,
    child_env: dict[str, str],
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    try:
        proc = subprocess.Popen(
            build_command(stella, options),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=options.cwd,
            env=child_env,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        stderr.write(f"oxagen-stella-agent: cannot start {stella} ({exc.strerror or exc})\n")
        return EXIT_USAGE

    assert proc.stdin is not None
    feeder = threading.Thread(target=_feed_stdin, args=(proc.stdin, prompt), daemon=True)
    try:
        with _SignalForwarder(proc):
            feeder.start()
            summary = _read_events(proc, options, stderr)
            returncode = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        feeder.join(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()

    return _report(summary, exit_code_of(returncode), stdout, stderr)


def _report(summary: RunSummary, code: int, stdout: TextIO, stderr: TextIO) -> int:
    if summary.preflight_reason:
        stderr.write(f"stella could not start the run: {summary.preflight_reason}\n")
    if summary.text:
        stdout.write(summary.text + "\n")
        stdout.flush()
    model = summary.model or "unknown"
    cost = f"{summary.cost_usd:.4f}" if summary.cost_usd is not None else "unknown"
    stderr.write(
        f"oxagen-stella-agent: model={model} cost_usd={cost} tool_calls={summary.tool_calls}\n"
    )
    if code == 0 and not summary.completed:
        stderr.write(
            "oxagen-stella-agent: Stella exited 0 but never sent run_complete, "
            "so the run may be incomplete.\n"
        )
        return EXIT_FAILURE
    return code
