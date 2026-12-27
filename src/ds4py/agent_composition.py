"""Explicit composition contracts for the agent command and runtime."""

from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, Self, runtime_checkable

from ds4py import ThinkMode
from ds4py._native.protocol import THINK_LEVEL_BASE

type ToolProfile = Literal["auto", "native", "pi"]

THINK_MODES = {
    "none": ThinkMode.NONE,
    "high": ThinkMode.HIGH,
    "max": ThinkMode.MAX,
    "low": ThinkMode.LOW,
    "medium": ThinkMode.MEDIUM,
}


def think_mode(args: Namespace) -> int:
    """Resolve the CLI's mutually exclusive think options to a native mode."""
    if args.think_mode is not None:
        return int(args.think_mode)
    if args.think_level is not None:
        return THINK_LEVEL_BASE + int(args.think_level)
    if args.think is not None:
        return THINK_MODES[args.think]
    return ThinkMode.HIGH


if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace
    from collections.abc import Callable, Sequence

    from pydantic_ai_harness.ask_user import Answerer as QuestionAnswerer
    from pydantic_ai_pax.plugins import Command, PluginHost
    from pydantic_ai_pax.ui.rendering.status import StatusSegment

    from ds4py.agent import AgentComponents
    from ds4py.capabilities.context import ContextComposition
    from ds4py.engine.sampling import SamplingPolicy
    from ds4py.engine.session import Session
    from ds4py.model import DS4Model
    from ds4py.runtime import AgentRuntime
    from ds4py.store import SessionStore
    from ds4py.tui_commands import SlashCommandRegistry


@dataclass(frozen=True)
class EngineOpenOptions:
    """Generic engine, model, and sampling inputs resolved by the core CLI."""

    model: str
    ctx: int
    backend: str | None
    think: int
    seed: int | None
    threads: int
    lib: Path | None
    tokens: int
    interactive: bool
    temperature: float | None
    top_k: int | None
    top_p: float | None
    min_p: float | None
    tool_profile: ToolProfile = "auto"
    presence_penalty: float | None = None
    mtp: bool = False


@dataclass(frozen=True)
class ConfiguredSession:
    """One configured session and the wrapper that owns its native resources."""

    session: Session
    sampling: SamplingPolicy
    close: Callable[[], None]
    sampling_provider: Callable[[], SamplingPolicy] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AgentExtension(Protocol):
    """Per-invocation hooks for composing a downstream agent command."""

    program: str

    def configure_parser(self, parser: ArgumentParser) -> None: ...

    def resolve_extension_config(self, args: Namespace, project_dir: Path) -> object: ...

    def open_session(
        self,
        options: EngineOpenOptions,
        project_dir: Path,
        extension_config: object,
    ) -> AbstractContextManager[ConfiguredSession]: ...

    def configure_commands(
        self,
        registry: SlashCommandRegistry,
        runtime: AgentRuntime,
    ) -> None: ...

    def before_identity_change(self) -> None: ...

    def after_identity_change(self) -> None: ...


class DefaultAgentExtension:
    """The unchanged core engine open path and no-op extension hooks."""

    program = "ds4py"

    def configure_parser(self, parser: ArgumentParser) -> None:
        pass

    def resolve_extension_config(self, args: Namespace, project_dir: Path) -> object:
        return None

    def open_session(
        self,
        options: EngineOpenOptions,
        project_dir: Path,
        extension_config: object,
    ) -> AbstractContextManager[ConfiguredSession]:
        from ds4py import open as open_engine  # noqa: PLC0415 - Preserve the CLI's monkeypatchable engine boundary.

        with ExitStack() as stack:
            engine = stack.enter_context(
                open_engine(
                    options.model,
                    ctx=options.ctx,
                    backend=options.backend,
                    think=options.think,
                    seed=options.seed,
                    threads=options.threads,
                    lib=options.lib,
                    mtp=options.mtp,
                )
            )
            sampling = engine.configure_sampling(
                temperature=options.temperature,
                top_k=options.top_k,
                top_p=options.top_p,
                min_p=options.min_p,
                presence_penalty=options.presence_penalty,
                seed=options.seed,
            )
            session = engine.session()
            return ConfiguredSession(
                session=session,
                sampling=sampling,
                close=stack.pop_all().close,
                sampling_provider=lambda: engine.sampling_defaults,
            )

    def configure_commands(
        self,
        registry: SlashCommandRegistry,
        runtime: AgentRuntime,
    ) -> None:
        pass

    def before_identity_change(self) -> None:
        pass

    def after_identity_change(self) -> None:
        pass


@runtime_checkable
class CapabilityAgentExtension(Protocol):
    """Optional hook that composes an agent extension's capability set.

    The runtime calls the hook once after the default components exist and
    before it wraps the agent. The extension receives the selected model and
    returns the components that the runtime uses. An extension that does not
    implement this method keeps the default composition unchanged.
    """

    def compose_capabilities(
        self,
        model: DS4Model,
        project_dir: Path,
        components: AgentComponents,
    ) -> AgentComponents: ...


@dataclass(frozen=True)
class PaxContributions:
    """Downstream commands and status segments for the Pax frontend."""

    commands: Sequence[Command] = ()
    status_segments: Sequence[StatusSegment] = ()


@runtime_checkable
class PaxAgentExtension(Protocol):
    """Optional Pax hooks a downstream agent extension may implement."""

    def configure_pax(
        self,
        host: PluginHost,
        runtime: AgentRuntime,
    ) -> PaxContributions: ...


def compose_runtime(  # noqa: PLR0913 - Runtime composition mirrors the public runtime feature set.
    options: EngineOpenOptions,
    project_dir: str | Path,
    *,
    read_only: bool = False,
    system: str | None = None,
    question_answerer: QuestionAnswerer | None = None,
    request_limit: int = 50,
    context: ContextComposition | None = None,
    store: SessionStore | None = None,
    project_trusted: bool = False,
    extension: AgentExtension | None = None,
    extension_config: object = None,
    before_identity_change: Callable[[], None] | None = None,
    after_identity_change: Callable[[], None] | None = None,
) -> tuple[AgentRuntime, Callable[[], None]]:
    """Compose one runtime and return the engine closer owned by its caller."""
    from ds4py.model import DS4Model  # noqa: PLC0415 - Avoid the runtime composition import cycle.
    from ds4py.runtime import AgentRuntime  # noqa: PLC0415 - Avoid the runtime composition import cycle.

    extension = DefaultAgentExtension() if extension is None else extension
    capability_composer = extension.compose_capabilities if isinstance(extension, CapabilityAgentExtension) else None
    # Keep the extension's context manager alive for the runtime's lifetime: the
    # protocol allows a generator-style open_session, whose cleanup would
    # otherwise run as soon as the temporary manager is collected.
    stack = ExitStack()
    try:
        configured = stack.enter_context(extension.open_session(options, Path(project_dir), extension_config))
        model = DS4Model(
            configured.session,
            sampling=configured.sampling,
            max_tokens=options.tokens,
            sampling_provider=configured.sampling_provider,
        )
        runtime = AgentRuntime(
            model,
            project_dir,
            read_only=read_only,
            system=system,
            interactive=options.interactive,
            question_answerer=question_answerer,
            request_limit=request_limit,
            tool_profile=options.tool_profile,
            context=context,
            project_trusted=project_trusted,
            before_identity_change=before_identity_change,
            after_identity_change=after_identity_change,
            store=store,
            capability_composer=capability_composer,
        )
    except BaseException:
        stack.close()
        raise
    return runtime, stack.close
