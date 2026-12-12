"""Expose one native AgentRuntime through Pax's packaged plugin API."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, override

from pydantic import BaseModel, ConfigDict
from pydantic_ai import UserError
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai_pax.plugins import (
    Command,
    ConversationChanged,
    ModelProvider,
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnEnd,
    TurnStart,
)

from ds4py import ThinkMode
from ds4py.agent_composition import EngineOpenOptions, ToolProfile, compose_runtime
from ds4py.engine.events import Synced
from ds4py.errors import VisionUnsupported
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.models import Model

    from ds4py.engine.lifecycle import SessionEvent


class DS4Settings(BaseModel):
    """Native engine and runtime settings supplied by the ds4py launcher."""

    model_config = ConfigDict(extra="forbid")

    model: str = "ds4flash.gguf"
    ctx: int = 100_000
    tokens: int = 50_000
    backend: str | None = None
    think: int = int(ThinkMode.HIGH)
    seed: int | None = None
    threads: int = 0
    lib: Path | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    tool_profile: ToolProfile = "auto"
    read_only: bool = False
    interactive: bool = True
    system: str | None = None
    store_root: Path
    request_limit: int = 100


class _StaticInstructions(AbstractCapability[None]):
    def __init__(self, text: str) -> None:
        self._text = text

    @override
    def get_instructions(self) -> str:
        return self._text


def _open_runtime(settings: DS4Settings, project_dir: Path) -> tuple[AgentRuntime, Callable[[], None]]:
    """Compose the native runtime and return its separate engine cleanup."""
    options = EngineOpenOptions(
        model=settings.model,
        ctx=settings.ctx,
        backend=settings.backend,
        think=settings.think,
        seed=settings.seed,
        threads=settings.threads,
        lib=settings.lib,
        tokens=settings.tokens,
        interactive=settings.interactive,
        temperature=settings.temperature,
        top_k=settings.top_k,
        top_p=settings.top_p,
        min_p=settings.min_p,
        tool_profile=settings.tool_profile,
    )
    return compose_runtime(
        options,
        project_dir,
        read_only=settings.read_only,
        system=settings.system,
        store=SessionStore(settings.store_root),
        request_limit=settings.request_limit,
    )


class DS4Plugin(Plugin[DS4Settings]):
    """Bridge Pax conversation events to one session-scoped ds4 runtime."""

    def __init__(self, host: PluginHost, settings: DS4Settings) -> None:
        super().__init__(host, settings)
        self.runtime, self._close_engine = _open_runtime(settings, Path(self.host.workspace))
        self._turn_messages: list[ModelMessage] | None = None
        self._last_sync = "none"
        self._last_compaction = "none"
        self._last_error: str | None = None
        self._forget_status_events = self.runtime.on_event(self._record_engine_event)

    @override
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        store = self.host.conversation.step_store
        if store is None:
            raise RuntimeError("the ds4 Pax plugin requires conversation persistence")
        return [
            _StaticInstructions(self.runtime.components.instructions),
            *self.runtime.components.hosted_components,
            *self.runtime.hosted_capabilities(store),
        ]

    def _record_engine_event(self, event: SessionEvent) -> None:
        inner = event.payload.get("event")
        if event.kind == "Synced" and isinstance(inner, Synced):
            self._last_sync = inner.plan.kind
        elif event.kind == "compacted":
            self._last_compaction = (
                f"compacted {event.payload['old_tokens']} → {event.payload['new_tokens']} tokens, "
                f"{event.payload['generated_tokens']} generated"
            )
        elif event.kind == "compaction_finished" and event.payload.get("outcome") != "compacted":
            self._last_compaction = str(event.payload.get("outcome", "unknown"))
        elif event.kind == "run_end":
            error = event.payload.get("error")
            self._last_error = None if error is None else str(error)

    @override
    def get_commands(self) -> Sequence[Command]:
        return (
            Command(
                name="compact",
                description="Compact the current history with the native ds4 engine",
                handler=self._compact,
                live=True,
                during_turn=True,
                args_during_turn=True,
            ),
            Command(
                name="context",
                description="Show native context use and compaction status",
                handler=self._context,
                during_turn=True,
            ),
            Command(
                name="interrupt",
                description="Cancel the running turn or command",
                handler=self._interrupt,
                during_turn=True,
            ),
            Command(
                name="engine",
                description="Show native engine status and the latest error",
                handler=self._engine,
                during_turn=True,
            ),
        )

    async def _compact(self, args: list[str]) -> str:
        if args:
            raise ValueError("Usage: /compact")
        result = await self.runtime.compact()
        if not result.dropped:
            return "Nothing to compact"
        await self.host.conversation.commit_messages(list(self.runtime.messages))
        return f"Compacted {result.dropped} messages; kept {result.kept} ({result.generated_tokens} generated tokens)"

    def _context(self, args: list[str]) -> str:
        if args:
            raise ValueError("Usage: /context")
        used = self.runtime.model.session.ctx_used
        total = self.runtime.context_size
        reserve = self.runtime.components.compactor.summary_reserve()
        return (
            f"Context: {used}/{total} tokens ({used / total:.1%})\n"
            f"Summary reserve: {reserve} tokens\n"
            f"Last sync: {self._last_sync}\n"
            f"Last compaction: {self._last_compaction}"
        )

    def _interrupt(self, args: list[str]) -> str:
        if args:
            raise ValueError("Usage: /interrupt")
        return "Interruption requested" if self.host.interrupt() else "No running turn or command"

    def _engine(self, args: list[str]) -> str:
        if args:
            raise ValueError("Usage: /engine")
        config = self.runtime.model.session.engine.config
        lines = [
            f"Engine status: {self.runtime.status}",
            f"Backend: {config.backend or 'auto'}",
            f"Model: {config.model}",
        ]
        if self._last_error is not None:
            lines.append(f"Last error: {self._last_error}")
        return "\n".join(lines)

    @override
    def get_model_providers(self) -> Sequence[ModelProvider]:
        return [ModelProvider(prefix="ds4", models=("current",), resolve=self._resolve_model)]

    def _resolve_model(self, name: str) -> Model:
        if name != "current":
            raise UserError(f"unknown ds4 model {name!r}; use ds4:current")
        return self.runtime.model

    @override
    async def on_session_start(self, event: SessionStart) -> None:
        await self.runtime.adopt_host_conversation(
            self.host.conversation.conversation_id,
            self.host.conversation.messages,
        )

    @override
    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        await self.runtime.adopt_host_conversation(
            event.conversation_id,
            self.host.conversation.messages,
        )

    async def _discard_rejected_image(self, error: BaseException | None) -> None:
        if not isinstance(error, VisionUnsupported):
            return
        previous = self._turn_messages
        current = list(self.host.conversation.messages)
        if previous is None or len(current) != len(previous) + 1 or current[:-1] != previous:
            return
        submitted = current[-1]
        if not isinstance(submitted, ModelRequest) or not any(
            isinstance(part, UserPromptPart) and not isinstance(part.content, str) for part in submitted.parts
        ):
            return
        await self.host.conversation.commit_messages(previous)

    @override
    async def on_turn_start(self, event: TurnStart) -> None:
        self._turn_messages = list(self.host.conversation.messages)
        self.runtime.begin_hosted_turn()

    @override
    async def on_turn_end(self, event: TurnEnd) -> None:
        try:
            if event.outcome == "failed":
                await self._discard_rejected_image(event.error)
            await self.runtime.end_hosted_turn(outcome=event.outcome, error=event.error)
            if event.outcome == "completed" and self.runtime.messages:
                await self.runtime.save()
        finally:
            self._turn_messages = None

    @override
    async def on_session_end(self, event: SessionEnd) -> None:
        try:
            await self.runtime.close()
        finally:
            self._forget_status_events()
            self._close_engine()
