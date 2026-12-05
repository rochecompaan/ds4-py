"""Issue-48 prototype: expose one AgentRuntime through Pax's full plugin API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, override

from pydantic import BaseModel
from pydantic_ai import UserError
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, Instrumentation
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai_harness import AskUser, Shell, Skills, ToolOutputLimits
from pydantic_ai_pax.plugins import (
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
from ds4py.agent_composition import DefaultAgentExtension, EngineOpenOptions
from ds4py.capabilities.file_system import DS4FileSystem
from ds4py.capabilities.shell_jobs import DS4ShellJobs
from ds4py.errors import EngineError
from ds4py.model import DS4Model
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.models import Model

_THINK_MODES = {
    "none": ThinkMode.NONE,
    "low": ThinkMode.LOW,
    "medium": ThinkMode.MEDIUM,
    "high": ThinkMode.HIGH,
    "max": ThinkMode.MAX,
}


class _StaticInstructions(AbstractCapability[None]):
    def __init__(self, text: str) -> None:
        self._text = text

    @override
    def get_instructions(self) -> str:
        return self._text


class DS4Settings(BaseModel):
    """Native engine settings; environment defaults keep a drop-in self-contained."""

    model: str = os.environ.get("DS4_MODEL", "ds4flash.gguf")
    ctx: int = int(os.environ.get("DS4_CTX", "100000"))
    tokens: int = 50_000
    backend: str | None = os.environ.get("DS4_BACKEND") or None
    think: Literal["none", "low", "medium", "high", "max"] = "high"
    seed: int | None = None
    threads: int = 0
    lib: Path | None = Path(os.environ["DS4_LIB"]) if bool(os.environ.get("DS4_LIB")) else None
    read_only: bool = False
    trust_project: bool = False
    system: str | None = None
    store_root: Path | None = None


class DS4Plugin(Plugin[DS4Settings]):
    """Bridge Pax conversation events to one session-scoped ds4 runtime."""

    runtime_override: ClassVar[AgentRuntime | None] = None

    def __init__(self, host: PluginHost, settings: DS4Settings) -> None:
        super().__init__(host, settings)
        self._close_engine: Callable[[], None] | None = None
        self._turn_messages: list[ModelMessage] | None = None
        if self.runtime_override is not None:
            self.runtime = self.runtime_override
            return
        if os.environ.get("DS4_FAKE_ENGINE") == "1":
            # Native launches must not import the fake engine's test/pytest dependencies.
            from fake_runtime import open_fake_runtime  # noqa: PLC0415

            self.runtime, self._close_engine = open_fake_runtime(self.host.workspace)
            return
        options = EngineOpenOptions(
            model=settings.model,
            ctx=settings.ctx,
            backend=settings.backend,
            think=_THINK_MODES[settings.think],
            seed=settings.seed,
            threads=settings.threads,
            lib=settings.lib,
            tokens=settings.tokens,
            interactive=True,
            temperature=None,
            top_k=None,
            top_p=None,
            min_p=None,
        )
        configured = DefaultAgentExtension().open_session(options, self.host.workspace, None).__enter__()
        try:
            model = DS4Model(configured.session, sampling=configured.sampling, max_tokens=options.tokens)
            self.runtime = AgentRuntime(
                model,
                self.host.workspace,
                read_only=settings.read_only,
                system=settings.system,
                interactive=True,
                store=SessionStore() if settings.store_root is None else SessionStore(settings.store_root),
                project_trusted=settings.trust_project,
            )
        except BaseException:
            configured.close()
            raise
        self._close_engine = configured.close

    @override
    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        store = self.host.conversation.step_store
        if store is None:
            raise RuntimeError("the ds4 spike requires Pax conversation persistence")
        stock_types = (DS4FileSystem, DS4ShellJobs, AskUser, Shell, Skills, ToolOutputLimits, Instrumentation)
        native_components = [
            component for component in self.runtime.components.components if not isinstance(component, stock_types)
        ]
        return [
            _StaticInstructions(self.runtime.components.instructions),
            *native_components,
            *self.runtime.hosted_capabilities(store),
        ]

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
        if not isinstance(error, EngineError) or str(error) != "image input requires M5 vision support":
            return
        previous = self._turn_messages
        current = self.host.conversation.messages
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
        self._turn_messages = self.host.conversation.messages
        self.runtime.begin_hosted_turn()

    @override
    async def on_turn_end(self, event: TurnEnd) -> None:
        try:
            if event.outcome == "failed":
                await self._discard_rejected_image(event.error)
            if event.outcome == "completed" and self.runtime.messages:
                await self.runtime.save()
        finally:
            self._turn_messages = None
            self.runtime.end_hosted_turn()

    @override
    async def on_session_end(self, event: SessionEnd) -> None:
        try:
            await self.runtime.close()
        finally:
            if self._close_engine is not None:
                self._close_engine()
