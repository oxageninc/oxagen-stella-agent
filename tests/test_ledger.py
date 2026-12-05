"""Tests for the Pre/Post tool call ID ledger."""

import json
import subprocess
import sys
from pathlib import Path

from oxagen_stella_agent.ledger import MAX_PENDING_PER_KEY, ToolCallLedger, call_key


def _ledger(tmp_path: Path, session: str = "sess-1") -> ToolCallLedger:
    return ToolCallLedger(session, str(tmp_path))


def test_post_gets_the_id_that_its_pre_pushed(tmp_path: Path):
    ledger = _ledger(tmp_path)
    pushed = ledger.push("bash", {"command": "ls"})

    assert pushed.startswith("toolu_")
    assert ledger.pop("bash", {"command": "ls"}) == pushed


def test_two_identical_calls_in_flight_pair_in_the_order_they_started(tmp_path: Path):
    ledger = _ledger(tmp_path)
    first = ledger.push("bash", {"command": "make"})
    second = ledger.push("bash", {"command": "make"})

    assert first != second
    assert ledger.pop("bash", {"command": "make"}) == first
    assert ledger.pop("bash", {"command": "make"}) == second


def test_pairing_works_across_separate_ledger_objects(tmp_path: Path):
    pushed = _ledger(tmp_path).push("bash", {"command": "ls"})

    assert _ledger(tmp_path).pop("bash", {"command": "ls"}) == pushed


def test_different_inputs_do_not_pair(tmp_path: Path):
    ledger = _ledger(tmp_path)
    ls_id = ledger.push("bash", {"command": "ls"})
    pwd_id = ledger.push("bash", {"command": "pwd"})

    assert ledger.pop("bash", {"command": "pwd"}) == pwd_id
    assert ledger.pop("bash", {"command": "ls"}) == ls_id


def test_different_tool_names_do_not_pair(tmp_path: Path):
    ledger = _ledger(tmp_path)
    read_id = ledger.push("read", {"path": "a"})

    assert ledger.pop("write", {"path": "a"}) != read_id
    assert ledger.pop("read", {"path": "a"}) == read_id


def test_key_order_in_the_input_does_not_change_the_pairing(tmp_path: Path):
    ledger = _ledger(tmp_path)
    pushed = ledger.push("edit", {"path": "a", "old": "x", "new": "y"})

    assert ledger.pop("edit", {"new": "y", "old": "x", "path": "a"}) == pushed


def test_post_without_a_pre_gets_a_fresh_id(tmp_path: Path):
    ledger = _ledger(tmp_path)

    first = ledger.pop("bash", {"command": "ls"})
    second = ledger.pop("bash", {"command": "ls"})

    assert first.startswith("toolu_")
    assert first != second


def test_a_popped_id_is_not_reused(tmp_path: Path):
    ledger = _ledger(tmp_path)
    pushed = ledger.push("bash", {"command": "ls"})
    ledger.pop("bash", {"command": "ls"})

    assert ledger.pop("bash", {"command": "ls"}) != pushed


def test_discard_forgets_an_id_whose_call_never_ran(tmp_path: Path):
    ledger = _ledger(tmp_path)
    denied = ledger.push("bash", {"command": "rm x"})
    ledger.discard("bash", {"command": "rm x"}, denied)
    later = ledger.push("bash", {"command": "rm x"})

    assert ledger.pop("bash", {"command": "rm x"}) == later


def test_sessions_keep_separate_files(tmp_path: Path):
    one = _ledger(tmp_path, "sess-1")
    two = _ledger(tmp_path, "sess-2")
    pushed = one.push("bash", {"command": "ls"})

    assert two.pop("bash", {"command": "ls"}) != pushed
    assert one.path != two.path
    assert one.path.parent == tmp_path / "oxagen-stella-agent"


def test_a_session_id_with_path_characters_stays_inside_the_directory(tmp_path: Path):
    ledger = _ledger(tmp_path, "../../evil/session")
    ledger.push("bash", {})

    assert ledger.path.parent == tmp_path / "oxagen-stella-agent"
    assert ledger.path.exists()


def test_clear_removes_the_session_file(tmp_path: Path):
    ledger = _ledger(tmp_path)
    ledger.push("bash", {"command": "ls"})
    assert ledger.path.exists()

    ledger.clear()

    assert not ledger.path.exists()


def test_clear_with_no_file_does_nothing(tmp_path: Path):
    _ledger(tmp_path).clear()


def test_the_state_file_is_private_and_holds_only_pending_ids(tmp_path: Path):
    ledger = _ledger(tmp_path)
    pushed = ledger.push("bash", {"command": "ls"})

    assert ledger.path.stat().st_mode & 0o777 == 0o600
    assert json.loads(ledger.path.read_text()) == {
        "pending": {call_key("bash", {"command": "ls"}): [pushed]}
    }


def test_a_corrupt_state_file_costs_the_pairing_but_not_the_call(tmp_path: Path):
    ledger = _ledger(tmp_path)
    ledger.push("bash", {"command": "ls"})
    ledger.path.write_text("not json", encoding="utf-8")

    fresh = ledger.pop("bash", {"command": "ls"})

    assert fresh.startswith("toolu_")


def test_pending_ids_for_one_key_are_capped(tmp_path: Path):
    ledger = _ledger(tmp_path)
    for _ in range(MAX_PENDING_PER_KEY + 10):
        ledger.push("bash", {"command": "ls"})

    state = json.loads(ledger.path.read_text())
    assert len(state["pending"][call_key("bash", {"command": "ls"})]) == MAX_PENDING_PER_KEY


PUSH_MANY = """
import sys
from oxagen_stella_agent.ledger import ToolCallLedger

ledger = ToolCallLedger("shared", sys.argv[1])
for _ in range(int(sys.argv[2])):
    ledger.push("bash", {"command": "ls"})
"""


def test_concurrent_processes_do_not_lose_ids(tmp_path: Path):
    workers = 4
    per_worker = 10
    processes = [
        subprocess.Popen([sys.executable, "-c", PUSH_MANY, str(tmp_path), str(per_worker)])
        for _ in range(workers)
    ]
    for process in processes:
        assert process.wait(timeout=60) == 0

    state = json.loads(ToolCallLedger("shared", str(tmp_path)).path.read_text())
    ids = state["pending"][call_key("bash", {"command": "ls"})]
    assert len(ids) == workers * per_worker
    assert len(set(ids)) == workers * per_worker
