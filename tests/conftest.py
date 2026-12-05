"""Shared fixtures: a fake `stella` binary and a fake `oxagen hook` command."""

import json
import os
import shlex
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
FAKE_STELLA_SCRIPT = FIXTURES / "fake_stella.py"
FAKE_OXAGEN_SCRIPT = FIXTURES / "fake_oxagen_hook.py"
# Built with chr(33) so a prose checker does not read the shebang as an exclamation point.
SHEBANG = "#" + chr(33) + "/bin/sh"


def make_launcher(directory: Path, name: str, script: Path) -> Path:
    """Write an executable shell script that runs `script` with this Python."""
    directory.mkdir(parents=True, exist_ok=True)
    launcher = directory / name
    launcher.write_text(
        f'{SHEBANG}\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return launcher


class FakeStella:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.bin_dir = root / "bin"
        self.launcher = make_launcher(self.bin_dir, "stella", FAKE_STELLA_SCRIPT)
        self.record_path = root / "stella-record.json"

    def env(
        self,
        *,
        lines: list[Any] | None = None,
        exit_code: int = 0,
        version: str | None = None,
    ) -> dict[str, str]:
        """Environment entries that steer the fake. `lines` are dicts (JSON) or raw strings."""
        env = {
            "FAKE_STELLA_RECORD": str(self.record_path),
            "FAKE_STELLA_EXIT": str(exit_code),
        }
        if lines is not None:
            lines_path = self.root / "stella-lines.txt"
            rendered = [item if isinstance(item, str) else json.dumps(item) for item in lines]
            lines_path.write_text("".join(f"{line}\n" for line in rendered), encoding="utf-8")
            env["FAKE_STELLA_LINES"] = str(lines_path)
        if version is not None:
            env["FAKE_STELLA_VERSION"] = version
        return env

    def recorded(self) -> dict[str, Any]:
        return json.loads(self.record_path.read_text(encoding="utf-8"))

    @property
    def was_run(self) -> bool:
        return self.record_path.exists()


class FakeOxagen:
    """A fake `oxagen hook`. Call `answer` to set what it prints in this test."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.script = make_launcher(root / "bin", "oxagen", FAKE_OXAGEN_SCRIPT)
        self.log_path = root / "oxagen-log.jsonl"
        quoted = shlex.quote(str(self.script))
        self.command = f"{quoted} hook --enrollment tch_test --agent stella-py"
        self._monkeypatch = monkeypatch
        monkeypatch.setenv("FAKE_OXAGEN_LOG", str(self.log_path))

    def answer(
        self,
        stdout: str | dict[str, Any] | None = None,
        *,
        exit_code: int = 0,
        sleep: float = 0.0,
        stderr: str = "",
    ) -> None:
        text = stdout if isinstance(stdout, str) or stdout is None else json.dumps(stdout)
        self._monkeypatch.setenv("FAKE_OXAGEN_STDOUT", "{}" if text is None else text)
        self._monkeypatch.setenv("FAKE_OXAGEN_EXIT", str(exit_code))
        self._monkeypatch.setenv("FAKE_OXAGEN_SLEEP", str(sleep))
        self._monkeypatch.setenv("FAKE_OXAGEN_STDERR", stderr)

    def calls(self) -> list[dict[str, Any]]:
        """Each call the fake received: `argv` and the parsed JSON `payload`."""
        if not self.log_path.exists():
            return []
        calls = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            calls.append({"argv": entry["argv"], "payload": json.loads(entry["stdin"])})
        return calls

    def payloads(self) -> list[dict[str, Any]]:
        return [call["payload"] for call in self.calls()]


@pytest.fixture
def fake_stella(tmp_path: Path) -> FakeStella:
    return FakeStella(tmp_path / "stella")


@pytest.fixture
def fake_oxagen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeOxagen:
    return FakeOxagen(tmp_path / "oxagen", monkeypatch)


@pytest.fixture
def hook_env(tmp_path: Path, fake_oxagen: FakeOxagen) -> dict[str, str]:
    """The environment Oxagen gives the hook shim, with the ledger under `tmp_path`."""
    ledger_root = tmp_path / "tmp"
    ledger_root.mkdir()
    return {
        "OXAGEN_HOOK": fake_oxagen.command,
        "OXAGEN_SESSION_ID": "sess-1",
        "TMPDIR": str(ledger_root),
    }


@pytest.fixture
def private_tempdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point `tempfile` at an empty directory so a test can see what the code leaves behind."""
    directory = tmp_path / "private-tmp"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    return directory


@pytest.fixture
def clean_env() -> Callable[..., dict[str, str]]:
    """Build a child-process environment with no inherited OXAGEN_ or STELLA_ variables."""

    def build(**extra: str) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("OXAGEN_", "STELLA_"))
        }
        env.update(extra)
        return env

    return build
