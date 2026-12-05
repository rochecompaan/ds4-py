"""Fake-native runtime used only by the issue-48 real-Pax UI probe."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, override

from pydantic_ai.messages import ToolReturnPart

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests/agent"), str(ROOT / "tests/engine")]

from test_runtime import BlockingModel, fake_engine, scripted_rounds

from ds4py.engine.sampling import SamplingPolicy
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.settings import ModelSettings
    from pydantic_ai.tools import RunContext

    from ds4py.model import DS4StreamedResponse


def _log(message: str) -> None:
    with (Path(os.environ["DS4_PAX_HOME"]) / "cancel-debug.log").open("a") as stream:
        stream.write(f"{time.monotonic()} {message}\n")


class ProbeRuntime(AgentRuntime):
    def cancel(self) -> None:
        _log(f"runtime.cancel active={self._active is not None}")
        super().cancel()


class PaxProbeModel(BlockingModel):
    """Block prompts containing 'slow'; release all other fake-native rounds."""

    @staticmethod
    def _response_script(messages: list[ModelMessage]) -> str | None:
        parts = messages[-1].parts
        if any(isinstance(part, ToolReturnPart) for part in parts):
            return "PAX_TOOL_OK"
        text = str(parts[-1].content)
        return {
            "Write pax-tool.txt": (
                "<tool_call><function=write_file><parameter=path>pax-tool.txt</parameter>"
                "<parameter=content>world</parameter></function></tool_call>"
            ),
            "after new": "PAX_NEW_OK",
            "after resume": "PAX_AFTER_RESUME_OK",
            "fresh process resume": "PAX_FRESH_RESUME_OK",
            "slow please": None,
        }.get(text, "TITLE_OK")

    @asynccontextmanager
    @override
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[object] | None = None,
    ) -> AsyncGenerator[DS4StreamedResponse]:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        if "slow" not in str(messages[-1].parts[-1].content):
            self.release.set()
        response = self._response_script(messages)
        if response is not None:
            self.session.engine.native.script = scripted_rounds(response)
        _log(f"model request entered response={response!r}")
        try:
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as stream:
                yield stream
        except asyncio.CancelledError:
            _log("model request cancelled")
            raise
        finally:
            _log("model request exited")


def open_fake_runtime(project: Path) -> tuple[AgentRuntime, Callable[[], None]]:
    """Build a tool-capable fake engine with deterministic responses for Pax UI checks."""
    engine = fake_engine(script=scripted_rounds("TITLE_OK"), payload_support=True)
    model = PaxProbeModel(engine.session(), sampling=SamplingPolicy(seed=1))
    store = SessionStore(Path(os.environ["DS4_PAX_HOME"]) / "ds4-native")
    runtime = ProbeRuntime(model, project, interactive=True, store=store, project_trusted=True)
    return runtime, engine.close
