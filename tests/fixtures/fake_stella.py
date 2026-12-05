"""A stand-in for the `stella` binary. Behavior comes from FAKE_STELLA_* variables.

FAKE_STELLA_VERSION        text for `--version` (default: the real agent's first lines)
FAKE_STELLA_LINES          file whose text the fake writes to stdout for `run`
FAKE_STELLA_EXIT           exit code for `run` (default 0)
FAKE_STELLA_RECORD         file that receives a JSON record of what the fake saw
FAKE_STELLA_WAIT_FOR_SIGNAL  set to wait for SIGINT or SIGTERM instead of exiting
FAKE_STELLA_READY_FILE     file the fake creates once it waits for a signal
FAKE_STELLA_SIGNAL_FILE    file that receives the number of the signal it caught
"""

import json
import os
import signal
import sys
import time
from pathlib import Path

DEFAULT_VERSION = "stella 0.9.444\ntarget:  aarch64-apple-darwin\nprofile: release\n"
WATCHED_ENV = (
    "STELLA_DISABLE_REFLECTION",
    "STELLA_MANAGED_SETTINGS",
    "OXAGEN_AGENT",
    "OXAGEN_SESSION_ID",
    "OXAGEN_HOOK",
    "OXAGEN_RUN_ID",
)


def record_run(argv: list[str], stdin_text: str) -> None:
    target = os.environ.get("FAKE_STELLA_RECORD")
    if not target:
        return
    settings_path = os.environ.get("STELLA_MANAGED_SETTINGS")
    settings = None
    settings_mode = None
    if settings_path and Path(settings_path).is_file():
        settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
        settings_mode = oct(Path(settings_path).stat().st_mode & 0o777)
    record = {
        "argv": argv,
        "cwd": os.getcwd(),
        "stdin": stdin_text,
        "env": {name: os.environ.get(name) for name in WATCHED_ENV},
        "settings": settings,
        "settings_mode": settings_mode,
    }
    Path(target).write_text(json.dumps(record), encoding="utf-8")


def wait_for_signal() -> None:
    def handler(signum: int, _frame: object) -> None:
        Path(os.environ["FAKE_STELLA_SIGNAL_FILE"]).write_text(str(signum), encoding="utf-8")
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    Path(os.environ["FAKE_STELLA_READY_FILE"]).write_text("ready", encoding="utf-8")
    while True:
        time.sleep(0.05)


def main() -> int:
    argv = sys.argv[1:]
    if argv == ["--version"]:
        sys.stdout.write(os.environ.get("FAKE_STELLA_VERSION", DEFAULT_VERSION))
        return 0
    stdin_text = sys.stdin.read()
    record_run(argv, stdin_text)
    if os.environ.get("FAKE_STELLA_WAIT_FOR_SIGNAL"):
        wait_for_signal()
    lines = os.environ.get("FAKE_STELLA_LINES")
    if lines:
        sys.stdout.write(Path(lines).read_text(encoding="utf-8"))
        sys.stdout.flush()
    return int(os.environ.get("FAKE_STELLA_EXIT", "0"))


if __name__ == "__main__":
    sys.exit(main())
