"""Parse the JSON lines that `stella run --output-format stream-json` prints.

Each line is one JSON object with a snake_case `type`. This module validates a line
into a Pydantic model chosen by `type`. A type it does not know becomes
`UnknownEvent`, so a newer Stella that adds events still parses. A line that is
not JSON, or a known type with the wrong fields, raises `StreamLineError`, and
the caller decides whether to log it.

Stella also prints one envelope instead of events when it fails before the run
starts: `{"schema_version":1,"status":"error","text":null,"reason":"..."}`.
"""

import json
from typing import Annotated, Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    TypeAdapter,
    ValidationError,
)


class _Line(BaseModel):
    model_config = ConfigDict(extra="ignore")


class TextDeltaEvent(_Line):
    """A live fragment of the answer. Stella's old name for this field was `text`."""

    type: Literal["text_delta"]
    delta: str = Field(validation_alias=AliasChoices("delta", "text"))


class TextEvent(_Line):
    """The full answer text, which replaces any deltas. Stella once called this field `delta`."""

    type: Literal["text"]
    text: str = Field(validation_alias=AliasChoices("text", "delta"))


class ToolCall(_Line):
    call_id: str
    name: str


class ToolStartEvent(_Line):
    type: Literal["tool_start"]
    call: ToolCall


class ToolError(_Line):
    message: str = ""


class ToolOutput(_Line):
    """Either `ok` carries the result or `error` carries a message."""

    ok: Any = None
    error: ToolError | str | None = None


class ToolResultEvent(_Line):
    type: Literal["tool_result"]
    call_id: str
    output: ToolOutput = Field(default_factory=ToolOutput)
    duration_ms: int | None = None


class ErrorEvent(_Line):
    type: Literal["error"]
    message: str
    retryable: bool = False


class TurnCompleteEvent(_Line):
    type: Literal["turn_complete"]
    model: str | None = None
    cost_usd: float | None = None


class RunCompleteEvent(_Line):
    type: Literal["run_complete"]
    model: str
    cost_usd: float


class PreflightErrorEnvelope(_Line):
    """The one line Stella prints when it fails before the run starts."""

    schema_version: int
    status: Literal["error"]
    text: str | None = None
    reason: str | None = None


class UnknownEvent(_Line):
    """Any event type this parser does not model."""

    type: str = ""


_TAGS = {
    "text_delta",
    "text",
    "tool_start",
    "tool_result",
    "error",
    "turn_complete",
    "run_complete",
}


def _tag_of(value: Any) -> str:
    if isinstance(value, dict):
        kind = value.get("type")
        if isinstance(kind, str):
            return kind if kind in _TAGS else "unknown"
        if value.get("status") == "error" and "schema_version" in value:
            return "envelope"
        return "unknown"
    kind = getattr(value, "type", None)
    if isinstance(kind, str) and kind in _TAGS:
        return kind
    if isinstance(value, PreflightErrorEnvelope):
        return "envelope"
    return "unknown"


StreamEvent = Annotated[
    Annotated[TextDeltaEvent, Tag("text_delta")]
    | Annotated[TextEvent, Tag("text")]
    | Annotated[ToolStartEvent, Tag("tool_start")]
    | Annotated[ToolResultEvent, Tag("tool_result")]
    | Annotated[ErrorEvent, Tag("error")]
    | Annotated[TurnCompleteEvent, Tag("turn_complete")]
    | Annotated[RunCompleteEvent, Tag("run_complete")]
    | Annotated[PreflightErrorEnvelope, Tag("envelope")]
    | Annotated[UnknownEvent, Tag("unknown")],
    Discriminator(_tag_of),
]

_ADAPTER: TypeAdapter[Any] = TypeAdapter(StreamEvent)


class StreamLineError(ValueError):
    """A line was not a valid stream event."""


def parse_line(line: str) -> Any:
    """Parse one output line into a stream event model. Raises `StreamLineError`."""
    try:
        data = json.loads(line)
    except ValueError as exc:
        raise StreamLineError("the line is not JSON") from exc
    try:
        return _ADAPTER.validate_python(data)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(part) for part in first.get("loc", ()))
        detail = first.get("msg", "invalid line")
        raise StreamLineError(f"{detail} ({where})" if where else detail) from exc


class RunSummary(BaseModel):
    """What the runner learned from one Stella run."""

    text: str = ""
    model: str | None = None
    cost_usd: float | None = None
    tool_calls: int = 0
    tool_errors: int = 0
    completed: bool = False
    errors: list[str] = Field(default_factory=list)
    preflight_reason: str | None = None


class StreamAccumulator:
    """Folds stream events into a `RunSummary`."""

    def __init__(self) -> None:
        self._deltas: list[str] = []
        self._final: str | None = None
        self.summary = RunSummary()

    def feed(self, event: Any) -> None:
        if isinstance(event, TextDeltaEvent):
            self._deltas.append(event.delta)
        elif isinstance(event, TextEvent):
            # The full text is authoritative. Deltas are a preview and may be garbled.
            self._final = event.text
            self._deltas.clear()
        elif isinstance(event, ToolStartEvent):
            self.summary.tool_calls += 1
        elif isinstance(event, ToolResultEvent):
            if event.output.error is not None:
                self.summary.tool_errors += 1
        elif isinstance(event, ErrorEvent):
            self.summary.errors.append(event.message)
        elif isinstance(event, RunCompleteEvent):
            self.summary.completed = True
            self.summary.model = event.model
            self.summary.cost_usd = event.cost_usd
        elif isinstance(event, PreflightErrorEnvelope):
            self.summary.preflight_reason = event.reason or "Stella failed before the run started"

    def result(self) -> RunSummary:
        """The summary with the final text filled in.

        The text is the last full `text` event. A run that sent no `text` event falls
        back to its deltas.
        """
        text = self._final if self._final is not None else "".join(self._deltas)
        return self.summary.model_copy(update={"text": text})
