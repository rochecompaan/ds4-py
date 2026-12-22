"""Expose one native AgentRuntime through Pax's packaged plugin API."""

from __future__ import annotations

import importlib
import json
import os
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, cast, override

from pydantic import BaseModel, ConfigDict
from pydantic_ai import UserError
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.messages import ModelRequest, UserPromptPart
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
from ds4py._native.tp import tp_config_from_mapping
from ds4py.agent_composition import (
    EngineOpenOptions,
    PaxAgentExtension,
    PaxContributions,
    ToolProfile,
    compose_runtime,
)
from ds4py.errors import Ds4pyError, VisionUnsupported
from ds4py.pax_commands import native_commands
from ds4py.pax_status import DS4Status
from ds4py.store import SessionStore

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.models import Model
    from pydantic_ai_pax.plugins import Command
    from pydantic_ai_pax.ui.rendering.status import StatusSegment

    from ds4py.agent_composition import AgentExtension
    from ds4py.runtime import AgentRuntime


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
    presence_penalty: float | None = None
    mtp: bool = False
    tool_profile: ToolProfile = "auto"
    vision_path: Path | None = None
    prefill_chunk: int = 0
    ssd_streaming: bool = False
    ssd_streaming_cold: bool = False
    ssd_cache_experts: int = 0
    ssd_cache_bytes: int = 0
    ssd_full_layers: int | None = None
    ssd_preload_experts: int = 0
    tp: dict[str, object] | None = None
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


_EXTENSION_FACTORY_ENV = "DS4_PAX_EXTENSION_FACTORY"
_EXTENSION_ARGV_ENV = "DS4_PAX_EXTENSION_ARGV"


def _extension_argv() -> list[str]:
    raw = os.environ.get(_EXTENSION_ARGV_ENV)
    if raw is None:
        raise Ds4pyError(f"{_EXTENSION_ARGV_ENV} is required when {_EXTENSION_FACTORY_ENV} is set")
    try:
        items = json.loads(raw)
    except json.JSONDecodeError as error:
        raise Ds4pyError(f"{_EXTENSION_ARGV_ENV} must be a JSON list of strings") from error
    if not isinstance(items, list):
        raise Ds4pyError(f"{_EXTENSION_ARGV_ENV} must be a JSON list of strings")
    argv: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise Ds4pyError(f"{_EXTENSION_ARGV_ENV} must contain only strings")
        argv.append(item)
    return argv


def _downstream_extension(project_dir: Path) -> tuple[AgentExtension | None, object]:
    """Reconstruct and configure the extension the launcher handed to this child."""
    factory = os.environ.get(_EXTENSION_FACTORY_ENV)
    if factory is None:
        return None, None
    argv = _extension_argv()
    module_name, separator, class_name = factory.partition(":")
    if not separator or not module_name or not class_name:
        raise Ds4pyError(f"{_EXTENSION_FACTORY_ENV} must name a module:Class, not {factory!r}")
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as error:
        raise Ds4pyError(f"cannot import the {_EXTENSION_FACTORY_ENV} class {factory}") from error
    # The launcher proved the class importable; a wrong class fails visibly at its first hook.
    extension = cast("AgentExtension", cls())
    from ds4py.agent_cli import parser  # noqa: PLC0415 - Keep the CLI out of the plugin's import path.

    args = parser(extension).parse_args(argv)
    return extension, extension.resolve_extension_config(args, project_dir)


def _open_runtime(
    settings: DS4Settings, project_dir: Path
) -> tuple[AgentRuntime, Callable[[], None], AgentExtension | None]:
    """Compose the native runtime and return its separate engine cleanup."""
    extension, extension_config = _downstream_extension(project_dir)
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
        presence_penalty=settings.presence_penalty,
        mtp=settings.mtp,
        tool_profile=settings.tool_profile,
        vision_path=settings.vision_path,
        prefill_chunk=settings.prefill_chunk,
        ssd_streaming=settings.ssd_streaming,
        ssd_streaming_cold=settings.ssd_streaming_cold,
        ssd_cache_experts=settings.ssd_cache_experts,
        ssd_cache_bytes=settings.ssd_cache_bytes,
        ssd_full_layers=settings.ssd_full_layers,
        ssd_preload_experts=settings.ssd_preload_experts,
        tp=tp_config_from_mapping(settings.tp),
    )
    runtime, close = compose_runtime(
        options,
        project_dir,
        read_only=settings.read_only,
        system=settings.system,
        store=SessionStore(settings.store_root),
        request_limit=settings.request_limit,
        extension=extension,
        extension_config=extension_config,
        before_identity_change=extension.before_identity_change if extension is not None else None,
        after_identity_change=extension.after_identity_change if extension is not None else None,
    )
    return runtime, close, extension


def _configure_pax(
    extension: AgentExtension | None,
    host: PluginHost,
    runtime: AgentRuntime,
) -> PaxContributions:
    if isinstance(extension, PaxAgentExtension):
        return extension.configure_pax(host, runtime)
    return PaxContributions()


def _duplicate_command_names(commands: Sequence[Command]) -> list[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for command in commands:
        if command.name in seen and command.name not in duplicates:
            duplicates.append(command.name)
        seen.add(command.name)
    return duplicates


class DS4Plugin(Plugin[DS4Settings]):
    """Bridge Pax conversation events to one session-scoped ds4 runtime."""

    def __init__(self, host: PluginHost, settings: DS4Settings) -> None:
        super().__init__(host, settings)
        runtime, close_engine, extension = _open_runtime(settings, Path(self.host.directory))
        try:
            contributions = _configure_pax(extension, self.host, runtime)
        except BaseException:
            close_engine()
            raise
        self.runtime = runtime
        self._close_engine = close_engine
        self.extension = extension
        self._contributions = contributions
        self._turn_messages: list[ModelMessage] | None = None
        self.status = DS4Status(runtime)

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

    @override
    def get_commands(self) -> Sequence[Command]:
        commands = [
            *native_commands(
                self.runtime,
                self.host.conversation,
                self.status,
                self.host.interrupt,
                lambda: self.status.turn_active,
            ),
            *self._contributions.commands,
        ]
        duplicates = _duplicate_command_names(commands)
        if duplicates:
            # Command collection runs after __init__'s guard, so failing here must clean up the engine.
            self._close_engine()
            raise UserError(f"duplicate Pax command names: {', '.join(duplicates)}")
        return commands

    @override
    def get_status_segments(self) -> Sequence[StatusSegment]:
        return (self.status.segment, *self._contributions.status_segments)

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
            reason=event.reason,
            fork_kind=event.fork_kind,
        )

    async def _discard_rejected_image(self, error: BaseException | None, *, cancelled: bool = False) -> None:
        # A cancelled image turn keeps its submission in Pax without an error, so
        # cancellation must repair by position, not by error type.
        if not cancelled and not isinstance(error, VisionUnsupported):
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
        self.status.begin_turn()
        self.runtime.begin_hosted_turn()

    @override
    async def on_turn_end(self, event: TurnEnd) -> None:
        try:
            repair_error: BaseException | None = None
            if event.outcome in ("failed", "cancelled"):
                try:
                    await self._discard_rejected_image(event.error, cancelled=event.outcome == "cancelled")
                except (OSError, sqlite3.Error) as error:
                    # The repair must not skip hosted finalization, but a silent
                    # failure would leave the rejected image in Pax history. End
                    # the turn first, then surface the repair error.
                    repair_error = error
            await self.runtime.end_hosted_turn(outcome=event.outcome, error=event.error)
            if event.outcome == "completed" and self.runtime.messages:
                await self.runtime.save()
            if repair_error is not None:
                raise repair_error
        finally:
            self.status.end_turn()
            self._turn_messages = None

    @override
    async def on_session_end(self, event: SessionEnd) -> None:
        try:
            await self.runtime.close()
        finally:
            self.status.close()
            self._close_engine()
