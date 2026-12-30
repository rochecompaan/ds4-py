"""Placeholder Mistral tool parser: reject native tool stanzas until PR 2."""

from typing import override

from .base import ToolParser

_UNAVAILABLE = "native Mistral tool parsing is unavailable until the next PR"


class Mistral(ToolParser):
    """Recognize ``[TOOL_CALLS]`` and fail without ever emitting a tool call.

    PR 2 replaces this placeholder with the real atomic ``[TOOL_CALLS]``/
    ``[ARGS]`` parser. Until then a Mistral tool stanza must never silently
    route through DeepSeek DSML or produce an executable call.
    """

    @override
    def _opening_forms(self) -> tuple[tuple[bytes, bool], ...]:
        return ((b"[TOOL_CALLS]", False),)

    @override
    def _capture_family(self) -> object:
        return None

    @override
    def _restore_family(self, state: object) -> None:
        if state is not None:
            raise TypeError("Mistral placeholder requires no family state")

    @override
    def _new_fork(self) -> Mistral:
        return type(self)(think_open=self.think_open, think_close=self.think_close)

    @override
    def _start(self, implicit_invoke: bool) -> None:
        # Never enter an active stanza: [TOOL_CALLS] outside thinking is an
        # explicit error until PR 2 adopts the real parser.
        self._fail(_UNAVAILABLE)

    @override
    def _parse(self) -> None:
        self._fail(_UNAVAILABLE)
