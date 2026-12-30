"""Mistral placeholder tool parser contract tests."""

from dataclasses import replace

from ds4py._native.fake import FakeNative
from ds4py._native.protocol import EngineInfo
from ds4py.engine.tool_syntax import make_parser
from ds4py.engine.tool_syntax.mistral import Mistral


def mistral_info() -> EngineInfo:
    return replace(FakeNative()._info, family="mistral5", is_mistral5=True)


def test_make_parser_selects_mistral_placeholder() -> None:
    parser = make_parser(mistral_info())
    assert isinstance(parser, Mistral)
    assert parser.think_open == b"[THINK]"
    assert parser.think_close == b"[/THINK]"


def test_mistral_tool_stanza_is_a_clear_error() -> None:
    parser = make_parser(mistral_info())
    snapshot = parser.feed(b"[TOOL_CALLS]read[ARGS]{}")
    assert snapshot.state == "ERROR"
    assert snapshot.error is not None and "unavailable" in snapshot.error
    assert snapshot.calls == ()


def test_mistral_tool_stanza_never_emits_a_call() -> None:
    parser = make_parser(mistral_info())
    parser.feed(b"[TOOL_CALLS]read[ARGS]{}\n")
    snapshot = parser.finish()
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_mistral_error_is_terminal_and_stable() -> None:
    parser = make_parser(mistral_info())
    first = parser.feed(b"[TOOL_CALLS]read[ARGS]{}")
    second = parser.feed(b"[TOOL_CALLS]write[ARGS]{}")
    assert first.state == "ERROR" and second.state == "ERROR"
    assert second == parser.finish()


def test_mistral_parser_forks_with_markers_and_error_state() -> None:
    parser = make_parser(mistral_info())
    parser.feed(b"[TOOL_CALLS]read[ARGS]{}")
    fork = parser.fork()
    assert isinstance(fork, Mistral)
    assert fork.think_open == b"[THINK]"
    assert fork.think_close == b"[/THINK]"
    assert fork.feed(b"").state == "ERROR"
    assert fork.feed(b"").calls == ()
