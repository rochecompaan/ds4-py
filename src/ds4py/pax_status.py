"""Cheap native-engine status projections for the Pax frontend."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ds4py.engine.events import Synced

if TYPE_CHECKING:
    from collections.abc import Callable

    from ds4py.engine.lifecycle import SessionEvent
    from ds4py.runtime import AgentRuntime


class DS4Status:
    """Track native context and engine state without synchronous worker calls."""

    def __init__(self, runtime: AgentRuntime) -> None:
        self._runtime = runtime
        self._ctx_used = 0
        self._last_sync = "none"
        self._last_compaction = "none"
        self._last_error: str | None = None
        self._turn_active = False
        self._unsubscribe: Callable[[], None] | None = runtime.on_event(self.handle_event)

    @property
    def turn_active(self) -> bool:
        return self._turn_active

    def begin_turn(self) -> None:
        self._turn_active = True

    def end_turn(self) -> None:
        self._turn_active = False

    def handle_event(self, event: SessionEvent) -> None:
        inner = event.payload.get("event")
        if event.kind == "Synced" and isinstance(inner, Synced):
            self._ctx_used = inner.pos
            self._last_sync = inner.plan.kind
        elif event.kind == "compacted":
            new_tokens = event.payload["new_tokens"]
            if not isinstance(new_tokens, int):
                raise TypeError("compacted new_tokens must be an integer")
            self._ctx_used = new_tokens
            self._last_compaction = (
                f"compacted {event.payload['old_tokens']} → {event.payload['new_tokens']} tokens, "
                f"{event.payload['generated_tokens']} generated"
            )
        elif event.kind == "compaction_finished" and event.payload.get("outcome") != "compacted":
            self._last_compaction = str(event.payload.get("outcome", "unknown"))
        elif event.kind == "run_end":
            error = event.payload.get("error")
            self._last_error = None if error is None else str(error)
        elif event.kind == "session_start":
            self._ctx_used = 0
            self._last_sync = "none"
            self._last_compaction = "none"

    def segment(self) -> str:
        return f"ds4 ctx {self._ctx_used}/{self._runtime.context_size}"

    def context_report(self) -> str:
        total = self._runtime.context_size
        reserve = self._runtime.components.compactor.summary_reserve()
        return (
            f"Context: {self._ctx_used}/{total} tokens ({self._ctx_used / total:.1%})\n"
            f"Summary reserve: {reserve} tokens\n"
            f"Last sync: {self._last_sync}\n"
            f"Last compaction: {self._last_compaction}"
        )

    def engine_report(self) -> str:
        config = self._runtime.model.session.engine.config
        lines = [
            f"Engine status: {self._runtime.status}",
            f"Backend: {config.backend or 'auto'}",
            f"Model: {config.model}",
            f"Context: {self._runtime.context_size} tokens",
        ]
        if self._last_error is not None:
            lines.append(f"Last error: {self._last_error}")
        return "\n".join(lines)

    def close(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
