"""Pair `PreToolUse` and `PostToolUse` events with one tool call ID.

Stella gives a hook no tool call ID, and it runs each hook in its own process.
Oxagen records a step from its `tool_use_id`, so the shim needs the same ID on
the `PreToolUse` and the `PostToolUse` of one call.

The ledger keeps a small JSON file per session. It holds a first-in, first-out
list of IDs for each key, where the key is a hash of the tool name and its
input. `PreToolUse` pushes a fresh ID. `PostToolUse` pops the oldest ID for
the same key, so two identical calls in flight pair in the order they started.
`fcntl.flock` guards the file, because hook processes can overlap.
"""

import contextlib
import fcntl
import hashlib
import json
import os
import re
import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

# A call that never gets a PostToolUse (a denied or declined call) leaves its ID behind.
# The cap bounds that residue.
MAX_PENDING_PER_KEY = 64

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


class LedgerState(BaseModel):
    pending: dict[str, list[str]] = Field(default_factory=dict)


def new_tool_use_id() -> str:
    return f"toolu_{uuid.uuid4().hex}"


def call_key(tool_name: str, tool_input: Any) -> str:
    """Hash a tool name and its input, written as JSON with the keys in sorted order."""
    sorted_input = json.dumps(tool_input, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{tool_name}\0{sorted_input}".encode()).hexdigest()


def ledger_dir(tmpdir: str | None = None) -> Path:
    return Path(tmpdir or tempfile.gettempdir()) / "oxagen-stella-agent"


class ToolCallLedger:
    """The ID ledger for one Oxagen session."""

    def __init__(self, session_id: str, tmpdir: str | None = None) -> None:
        self.directory = ledger_dir(tmpdir)
        self.path = self.directory / f"{_UNSAFE.sub('_', session_id)}.json"

    def push(self, tool_name: str, tool_input: Any) -> str:
        """Record a new call and return its ID."""
        key = call_key(tool_name, tool_input)
        tool_use_id = new_tool_use_id()
        with self._locked() as state:
            ids = state.pending.setdefault(key, [])
            ids.append(tool_use_id)
            del ids[:-MAX_PENDING_PER_KEY]
        return tool_use_id

    def pop(self, tool_name: str, tool_input: Any) -> str:
        """Return the oldest pending ID for this call, or a fresh ID when none is pending."""
        key = call_key(tool_name, tool_input)
        with self._locked() as state:
            ids = state.pending.get(key)
            if not ids:
                return new_tool_use_id()
            tool_use_id = ids.pop(0)
            if not ids:
                del state.pending[key]
            return tool_use_id

    def discard(self, tool_name: str, tool_input: Any, tool_use_id: str) -> None:
        """Forget an ID whose call never ran, so a later identical call pairs correctly."""
        key = call_key(tool_name, tool_input)
        with self._locked() as state:
            ids = state.pending.get(key, [])
            if tool_use_id in ids:
                ids.remove(tool_use_id)
            if not ids:
                state.pending.pop(key, None)

    def clear(self) -> None:
        """Delete the session's file. Holds the lock while deleting, so no writer races it."""
        try:
            fd = os.open(self.path, os.O_RDWR)
        except FileNotFoundError:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with contextlib.suppress(FileNotFoundError):
                self.path.unlink()
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[LedgerState]:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            state = _read_state(fd)
            yield state
            _write_state(fd, state)
        finally:
            os.close(fd)  # closing the descriptor releases the lock


def _read_state(fd: int) -> LedgerState:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while chunk := os.read(fd, 65536):
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw.strip():
        return LedgerState()
    try:
        return LedgerState.model_validate_json(raw)
    except ValidationError:
        # A torn or foreign file only costs the pairing, so start over.
        return LedgerState()


def _write_state(fd: int, state: LedgerState) -> None:
    data = state.model_dump_json().encode()
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]
