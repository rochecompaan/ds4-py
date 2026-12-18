"""A downstream-style agent extension for the Pax child-composition tests."""

from __future__ import annotations

import argparse
import json
import os
import tomllib
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, override

from pydantic_ai_pax.plugins import Command

from ds4py.agent_composition import (
    ConfiguredSession,
    DefaultAgentExtension,
    EngineOpenOptions,
    PaxContributions,
)
from ds4py.engine.sampling import SamplingPolicy
from ds4py.engine.session import Session

if TYPE_CHECKING:
    from pydantic_ai_pax.plugins import PluginHost

    from ds4py.runtime import AgentRuntime

_EVENTS_ENV = "DS4_TEST_PAX_EXTENSION_EVENTS"
_RECORD_CLOSE_ENV = "DS4_TEST_PAX_EXTENSION_RECORD_CLOSE"
_RECORD_CONTRIBUTIONS_ENV = "DS4_TEST_PAX_EXTENSION_RECORD_CONTRIBUTIONS"


class DownstreamExtension(DefaultAgentExtension):
    """Record the configuration, session, and identity events of one Pax child."""

    program = "downstream-agent"

    def __init__(self) -> None:
        self._session: Session | None = None
        self._config: dict[str, str] | None = None

    @override
    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--extension-value")

    @override
    def resolve_extension_config(self, args: argparse.Namespace, project_dir: Path) -> object:
        settings = tomllib.loads((project_dir / "pyproject.toml").read_text(encoding="utf-8"))
        config = {"cli": args.extension_value, "project": settings["tool"]["pax_test"]["value"]}
        self._config = config
        self._record("resolve", extension_config=config)
        return config

    @override
    def open_session(
        self,
        options: EngineOpenOptions,
        project_dir: Path,
        extension_config: object,
    ) -> ConfiguredSession:
        stack = ExitStack()
        configured = stack.enter_context(DefaultAgentExtension().open_session(options, project_dir, extension_config))
        self._session = configured.session
        self._record(
            "open",
            extension_config=extension_config,
            options=asdict(options),
            project_dir=str(project_dir),
        )
        close = stack.pop_all().close

        def close_session() -> None:
            try:
                close()
            finally:
                if os.environ.get(_RECORD_CLOSE_ENV) is not None:
                    self._record("close", extension_config=extension_config)

        return ConfiguredSession(
            session=configured.session,
            sampling=SamplingPolicy(temperature=0.125, top_k=7),
            close=close_session,
        )

    def configure_pax(self, host: PluginHost, runtime: AgentRuntime) -> PaxContributions:
        config = self._config
        assert config is not None, "resolve_extension_config() runs before configure_pax()"
        cli = config["cli"]
        if cli == "contribution-failure":
            raise RuntimeError("downstream Pax contribution failure")
        command_name = "context" if cli == "duplicate-command" else "downstream"

        def downstream(args: list[str]) -> str:
            if args:
                raise ValueError(f"Usage: /{command_name}")
            return cli

        def downstream_status() -> str:
            return "downstream ready"

        contributions = PaxContributions(
            commands=[
                Command(
                    name=command_name,
                    description="Show the configured downstream CLI value",
                    handler=downstream,
                )
            ],
            status_segments=(downstream_status,),
        )
        if os.environ.get(_RECORD_CONTRIBUTIONS_ENV) is not None:
            self._record(
                "contributions",
                extension_config=config,
                session_id=self._session_id(),
                commands=[command.name for command in contributions.commands],
                status_segments=len(contributions.status_segments),
            )
        return contributions

    @override
    def before_identity_change(self) -> None:
        self._record("before-identity", session_id=self._session_id())

    @override
    def after_identity_change(self) -> None:
        self._record("after-identity", session_id=self._session_id())

    def _session_id(self) -> str:
        assert self._session is not None, "open_session() owns the native session before identity hooks run"
        return self._session.id

    def _record(self, event: str, **fields: object) -> None:
        with Path(os.environ[_EVENTS_ENV]).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, **fields}, default=str) + "\n")
