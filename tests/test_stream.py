"""Tests for parsing Stella's stream-json lines and folding them into a run summary."""

import json

import pytest

from oxagen_stella_agent.stream import (
    ErrorEvent,
    PreflightErrorEnvelope,
    RunCompleteEvent,
    StreamAccumulator,
    StreamLineError,
    TextDeltaEvent,
    TextEvent,
    ToolResultEvent,
    ToolStartEvent,
    TurnCompleteEvent,
    UnknownEvent,
    parse_line,
)


def line(**fields: object) -> str:
    return json.dumps(fields)


def fold(*lines: str) -> StreamAccumulator:
    accumulator = StreamAccumulator()
    for text in lines:
        accumulator.feed(parse_line(text))
    return accumulator


# --- parse_line ----------------------------------------------------------------


def test_text_delta_reads_delta():
    event = parse_line(line(type="text_delta", delta="Hel"))

    assert isinstance(event, TextDeltaEvent)
    assert event.delta == "Hel"


def test_text_delta_accepts_the_old_text_key():
    event = parse_line(line(type="text_delta", text="Hel"))

    assert isinstance(event, TextDeltaEvent)
    assert event.delta == "Hel"


def test_text_reads_text():
    event = parse_line(line(type="text", text="Hello."))

    assert isinstance(event, TextEvent)
    assert event.text == "Hello."


def test_text_accepts_the_old_delta_key():
    event = parse_line(line(type="text", delta="Hello."))

    assert isinstance(event, TextEvent)
    assert event.text == "Hello."


def test_tool_start_reads_the_call():
    event = parse_line(
        line(type="tool_start", call={"call_id": "c1", "name": "bash", "input": {"command": "ls"}})
    )

    assert isinstance(event, ToolStartEvent)
    assert (event.call.call_id, event.call.name) == ("c1", "bash")


def test_tool_result_with_an_ok_output():
    event = parse_line(
        line(type="tool_result", call_id="c1", output={"ok": {"text": "a.txt"}}, duration_ms=12)
    )

    assert isinstance(event, ToolResultEvent)
    assert event.output.error is None
    assert event.duration_ms == 12


def test_tool_result_with_an_error_output():
    output = {"error": {"message": "denied"}}
    event = parse_line(line(type="tool_result", call_id="c1", output=output, duration_ms=1))

    assert isinstance(event, ToolResultEvent)
    assert event.output.error is not None
    assert event.output.error.message == "denied"


def test_error_event_reads_message_and_retryable():
    event = parse_line(line(type="error", message="rate limited", retryable=True))

    assert isinstance(event, ErrorEvent)
    assert (event.message, event.retryable) == ("rate limited", True)


def test_turn_complete_and_run_complete():
    turn = parse_line(line(type="turn_complete", model="m", cost_usd=0.01))
    done = parse_line(line(type="run_complete", model="anthropic/claude", cost_usd=0.25))

    assert isinstance(turn, TurnCompleteEvent)
    assert isinstance(done, RunCompleteEvent)
    assert (done.model, done.cost_usd) == ("anthropic/claude", 0.25)


def test_the_preflight_envelope_parses_without_a_type():
    event = parse_line('{"schema_version":1,"status":"error","text":null,"reason":"no API key"}')

    assert isinstance(event, PreflightErrorEnvelope)
    assert event.reason == "no API key"
    assert event.text is None


def test_an_unknown_type_becomes_an_unknown_event():
    event = parse_line(line(type="step_usage", tokens=12, extra={"a": 1}))

    assert isinstance(event, UnknownEvent)
    assert event.type == "step_usage"


def test_a_known_type_ignores_members_the_model_does_not_list():
    event = parse_line(line(type="text", text="Hi", sub_agent_id="a1", task_id=3))

    assert isinstance(event, TextEvent)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "",
        "[]",
        '"text"',
        "42",
        '{"type": 5}',
        '{"type": "text"}',
        '{"type": "run_complete", "model": "m"}',
        '{"type": "tool_start", "call": "c1"}',
    ],
)
def test_a_malformed_line_raises_stream_line_error(text: str):
    with pytest.raises(StreamLineError):
        parse_line(text)


# --- StreamAccumulator ---------------------------------------------------------


def test_deltas_then_the_authoritative_text_gives_the_text():
    accumulator = fold(
        line(type="text_delta", delta="Hel"),
        line(type="text_delta", delta="lo, wor"),
        line(type="text", text="Hello, world."),
    )

    assert accumulator.result().text == "Hello, world."


def test_the_authoritative_text_replaces_garbled_deltas():
    accumulator = fold(
        line(type="text_delta", delta="Hel"),
        line(type="text_delta", delta="Hel"),
        line(type="text_delta", delta="lo"),
        line(type="text", text="Hello"),
    )

    assert accumulator.result().text == "Hello"


def test_the_last_text_event_is_the_final_text():
    accumulator = fold(
        line(type="text", text="I will run the tests."),
        line(type="text_delta", delta="All pass"),
        line(type="text", text="All tests pass."),
    )

    assert accumulator.result().text == "All tests pass."


def test_a_run_with_only_deltas_falls_back_to_them():
    accumulator = fold(line(type="text_delta", delta="Hel"), line(type="text_delta", delta="lo"))

    assert accumulator.result().text == "Hello"


def test_a_run_with_no_text_has_empty_text():
    assert fold(line(type="run_complete", model="m", cost_usd=0.1)).result().text == ""


def test_run_complete_sets_model_cost_and_completed():
    summary = fold(line(type="run_complete", model="m", cost_usd=0.5)).result()

    assert (summary.completed, summary.model, summary.cost_usd) == (True, "m", 0.5)


def test_a_run_without_run_complete_is_not_completed():
    summary = fold(line(type="turn_complete", model="m", cost_usd=0.1)).result()

    assert summary.completed is False
    assert summary.model is None


def test_tool_calls_and_tool_errors_are_counted():
    summary = fold(
        line(type="tool_start", call={"call_id": "c1", "name": "bash"}),
        line(type="tool_result", call_id="c1", output={"ok": {}}, duration_ms=1),
        line(type="tool_start", call={"call_id": "c2", "name": "bash"}),
        line(type="tool_result", call_id="c2", output={"error": {"message": "x"}}, duration_ms=1),
    ).result()

    assert (summary.tool_calls, summary.tool_errors) == (2, 1)


def test_error_events_are_collected():
    summary = fold(line(type="error", message="boom", retryable=False)).result()

    assert summary.errors == ["boom"]


def test_unknown_events_change_nothing():
    summary = fold(line(type="step_usage", tokens=1)).result()

    assert summary.model_dump() == StreamAccumulator().result().model_dump()


def test_the_preflight_envelope_sets_the_reason():
    envelope = '{"schema_version":1,"status":"error","text":null,"reason":"no API key"}'

    summary = fold(envelope).result()

    assert summary.preflight_reason == "no API key"
    assert summary.completed is False
