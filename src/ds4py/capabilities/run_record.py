"""Append harness and engine events to a JSONL telemetry file."""

import json
from contextlib import suppress
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast, override

from pydantic_ai.capabilities import AbstractCapability

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic_ai.messages import AgentStreamEvent
    from pydantic_ai.tools import RunContext

    from ds4py._json import JsonValue
    from ds4py.engine.lifecycle import SessionEvent
    from ds4py.engine.session import Session


def _json_safe(value: object) -> JsonValue:
    """Return ``value`` as JSON types, encoding byte payloads as explicit hex."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_safe(getattr(value, field.name)) for field in fields(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _event_payload(event: object) -> dict[str, JsonValue]:
    """Flatten one harness event without deep-copying it."""
    attributes = getattr(event, "__dict__", None)
    if not attributes:
        return {"repr": str(event)}
    return {str(key): _json_safe(item) for key, item in attributes.items()}


class DS4RunRecord(AbstractCapability):
    """Subscribe to runtime-bridged harness events and engine events.

    Every line carries the timestamp, kind, session id, run id and a JSON-safe
    payload, and each line is flushed by its own open/append/close. A failed
    write is reported through ``failure`` so a caller can surface it: the
    session-bus path swallows it (a listener must not break the engine) while
    the harness hook raises it (a run must not report success without a record).
    """

    def __init__(self, session: Session, path: str | Path) -> None:
        self.session = session
        self.path = Path(path)
        self.failure: OSError | None = None
        self._run_id: str | None = None
        self._defer_identity = False
        self._written_run_end = None
        self._run_end_offset: int | None = None
        self._subscribed = False
        if hasattr(session, "on_event"):
            session.on_event(self._on_engine_event)
            self._subscribed = True

    def relocate(self, path: str | Path) -> None:
        """Point later lines at another session directory."""
        self.path = Path(path)

    @override
    async def for_run(self, ctx: RunContext[object]) -> DS4RunRecord:
        if not self._subscribed and hasattr(self.session, "on_event"):
            self.session.on_event(self._on_engine_event)
            self._subscribed = True
        if not self._defer_identity:
            self._run_id = getattr(ctx, "run_id", None)
        return self

    def defer_identity(self) -> None:
        """Let an owning runtime set identity after admitting each run."""
        self._defer_identity = True

    def begin_run(self, run_id: str) -> None:
        """Set shared event identity only after runtime admission succeeds."""
        self._run_id = run_id

    def _write(self, record: dict[str, object]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as error:
            self.failure = error
            raise

    def _line(self, kind: str, payload: Mapping[str, object]) -> dict[str, object]:
        values = cast("dict[str, JsonValue]", _json_safe(dict(payload)))
        return {
            "ts": datetime.now(UTC).isoformat(),
            "kind": kind,
            "session_id": getattr(self.session, "id", None),
            "run_id": values.pop("run_id", self._run_id),
            "payload": values,
        }

    def write_run_end(self, **payload: object) -> None:
        """Persist a terminal line before publishing its matching bus event."""
        line = self._line("run_end", payload)
        try:
            offset = self.path.stat().st_size
        except FileNotFoundError:
            offset = 0
        try:
            self._write(line)
        except OSError:
            with suppress(OSError), self.path.open("r+b") as handle:
                # Rollback must not replace the original terminal write error.
                handle.truncate(offset)
            raise
        written_payload = cast("dict[str, JsonValue]", line["payload"])
        self._written_run_end = (line["run_id"], written_payload.get("status"))
        self._run_end_offset = offset

    def rollback_run_end(self) -> None:
        """Withdraw a persisted terminal line before its matching bus event is published."""
        if self._written_run_end is None:
            return
        offset = self._run_end_offset
        if offset is not None:
            with suppress(OSError), self.path.open("r+b") as handle:
                handle.truncate(offset)
        self._written_run_end = None
        self._run_end_offset = None

    def _on_engine_event(self, event: SessionEvent) -> None:
        kind = getattr(event, "kind", type(event).__name__)
        payload = dict(getattr(event, "payload", {}) or {})
        if kind == "agent_event":
            harness_event = payload.get("event")
            line = self._line(type(harness_event).__name__, _event_payload(harness_event))
            line["conversation_id"] = payload.get("conversation_id")
            if payload.get("run_id") is not None:
                line["run_id"] = payload["run_id"]
        else:
            terminal = (payload.get("run_id", self._run_id), payload.get("status"))
            if kind == "run_end" and terminal == self._written_run_end:
                self._written_run_end = None
                self._run_end_offset = None
                return
            line = self._line(kind, payload)
        with suppress(OSError):
            # Telemetry must never break the engine that is publishing.
            self._write(line)

    @override
    async def on_event(self, ctx: RunContext[object], *, event: AgentStreamEvent) -> None:
        if self.failure is not None:
            raise self.failure
