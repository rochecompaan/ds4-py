"""Scripted native engines for the Pax 0.79 integration spike."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.engine.sampling import SamplingPolicy
from ds4py.model import DS4Model
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

READ_HELLO = "<tool_call><function=read_file><parameter=path>hello.txt</parameter></function></tool_call>"


class ScriptedRounds:
    """Return one scripted native response for each successive model request."""

    def __init__(self, *rounds: str) -> None:
        self._rounds = [tuple(tokenize_rendered(text)) for text in rounds]
        self._round = -1

    def __call__(self, prompt: Sequence[int], generated: Sequence[int]) -> int:
        del prompt
        if not generated:
            self._round += 1
        tokens = self._rounds[min(self._round, len(self._rounds) - 1)]
        return tokens[len(generated)] if len(generated) < len(tokens) else FAKE_EOS


def build_runtime(
    project_dir: Path, *rounds: str, think: ThinkMode = ThinkMode.NONE
) -> tuple[AgentRuntime, Callable[[], None]]:
    """Build a runtime and engine closer whose native rounds require no model files."""
    info = replace(
        FakeNative()._info,
        name="pax79-spike",
        family="qwen",
        is_deepseek41=False,
        is_glm_dsa=False,
        is_qwen4=True,
    )
    native = FakeNative(info=info, script=ScriptedRounds(*rounds))
    engine = ds4py.open("spike.gguf", ctx=65536, think=think, native=native)
    model = DS4Model(engine.session(), sampling=SamplingPolicy(seed=1))
    runtime = AgentRuntime(model, project_dir, store=SessionStore(project_dir / ".ds4-spike-home"))
    return runtime, engine.close
