"""Mistral [TOOL_CALLS]/[ARGS] atomic tool parser contract tests."""

from dataclasses import replace
from typing import Any

import pytest

from ds4py._native.fake import FakeNative
from ds4py._native.protocol import EngineInfo
from ds4py.engine.tool_syntax import make_parser
from ds4py.engine.tool_syntax.mistral import Mistral


def mistral_info() -> EngineInfo:
    return replace(FakeNative()._info, family="mistral5", is_mistral5=True)


def parse(data: str | bytes, *, end_of_turn: bool = True, chunks: Any = None) -> Any:
    parser = make_parser(mistral_info())
    raw = data.encode() if isinstance(data, str) else data
    if chunks is None:
        parser.feed(raw)
    else:
        for offset in range(0, len(raw), chunks):
            parser.feed(raw[offset : offset + chunks])
    return parser.finish(end_of_turn=end_of_turn)


def calls_of(snapshot: Any) -> Any:
    return [(call.name, dict(call.args), call.raw) for call in snapshot.calls]


SINGLE = '[TOOL_CALLS]read[ARGS]{"path":"README.md"}'
TWO = SINGLE + '[TOOL_CALLS]bash[ARGS]{"command":"ls","refresh_sec":2}'


def test_make_parser_selects_mistral_with_think_markers() -> None:
    parser = make_parser(mistral_info())
    assert isinstance(parser, Mistral)
    assert parser.think_open == b"[THINK]"
    assert parser.think_close == b"[/THINK]"


@pytest.mark.parametrize("chunks", [1, 7, 4096], ids=lambda size: f"chunk-{size}")
def test_every_byte_split_parses_one_call(chunks: int) -> None:
    snapshot = parse(SINGLE, chunks=chunks)
    assert snapshot.state == "DONE", snapshot.error
    assert calls_of(snapshot) == [("read", {"path": "README.md"}, SINGLE)]


@pytest.mark.parametrize("chunks", [1, 7, 4096], ids=lambda size: f"chunk-{size}")
def test_adjacent_calls_parse_atomically(chunks: int) -> None:
    snapshot = parse(TWO, chunks=chunks)
    assert snapshot.state == "DONE", snapshot.error
    assert calls_of(snapshot) == [
        ("read", {"path": "README.md"}, SINGLE),
        ("bash", {"command": "ls", "refresh_sec": 2}, '[TOOL_CALLS]bash[ARGS]{"command":"ls","refresh_sec":2}'),
    ]


def test_prose_before_calls_is_ordinary_and_still_parses() -> None:
    snapshot = parse("I will run it.\n" + TWO)
    assert snapshot.state == "DONE", snapshot.error
    assert [call[0] for call in calls_of(snapshot)] == ["read", "bash"]


def test_thinking_before_calls_is_allowed() -> None:
    snapshot = parse("[THINK]reasoning[/THINK]" + TWO)
    assert snapshot.state == "DONE", snapshot.error
    assert [call[0] for call in calls_of(snapshot)] == ["read", "bash"]


def test_whitespace_between_calls_is_ignored() -> None:
    snapshot = parse(SINGLE + " \t\r\n" + "[TOOL_CALLS]bash[ARGS]{}")
    assert snapshot.state == "DONE", snapshot.error
    assert [call[0] for call in calls_of(snapshot)] == ["read", "bash"]


def test_delimiters_inside_json_strings_are_data() -> None:
    data = '[TOOL_CALLS]bash[ARGS]{"command":"echo \\"[TOOL_CALLS]\\" [ARGS]\\n","refresh_sec": 2}'
    snapshot = parse(data)
    assert snapshot.state == "DONE", snapshot.error
    assert calls_of(snapshot) == [("bash", {"command": 'echo "[TOOL_CALLS]" [ARGS]\n', "refresh_sec": 2}, data)]


@pytest.mark.parametrize(
    ("args_text", "expected"),
    [
        ('{"s":"x","i":2,"f":1.5,"b":true,"n":null}', {"s": "x", "i": 2, "f": 1.5, "b": True, "n": None}),
        ('{"arr":[1,"two",false]}', {"arr": [1, "two", False]}),
        ('{"obj":{"nested":{"deep":"value"}}}', {"obj": {"nested": {"deep": "value"}}}),
        ('{"negative":-3,"exp":1e2}', {"negative": -3, "exp": 100.0}),
        ("{}", {}),
    ],
)
def test_typed_json_arguments(args_text: str, expected: Any) -> None:
    data = "[TOOL_CALLS]tool[ARGS]" + args_text
    snapshot = parse(data)
    assert snapshot.state == "DONE", snapshot.error
    assert dict(calls_of(snapshot)[0][1]) == expected


def test_json_whitespace_is_preserved_in_raw() -> None:
    data = '[TOOL_CALLS]bash[ARGS]{ "command" : "ls" , "refresh_sec" : 2 }'
    snapshot = parse(data)
    assert snapshot.state == "DONE", snapshot.error
    assert calls_of(snapshot)[0][2] == data
    assert dict(calls_of(snapshot)[0][1]) == {"command": "ls", "refresh_sec": 2}


def test_duplicate_argument_keys_are_rejected() -> None:
    snapshot = parse('[TOOL_CALLS]bash[ARGS]{"command":"ok","command":"bad"}')
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()
    assert "JSON object" in (snapshot.error or "")


def test_nul_escape_is_rejected() -> None:
    snapshot = parse('[TOOL_CALLS]bash[ARGS]{"command":"one\\u0000two"}')
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_raw_nul_is_rejected() -> None:
    snapshot = parse(b'[TOOL_CALLS]bash[ARGS]{"command":"one\x00two"}')
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_invalid_escape_is_rejected() -> None:
    snapshot = parse('[TOOL_CALLS]bash[ARGS]{"command":"one\\xtwo"}')
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_invalid_unicode_escape_is_rejected() -> None:
    snapshot = parse('[TOOL_CALLS]bash[ARGS]{"command":"one\\uZZZZtwo"}')
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_raw_control_byte_in_string_is_rejected() -> None:
    snapshot = parse(b'[TOOL_CALLS]bash[ARGS]{"command":"one\x01two"}')
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_excess_nesting_is_rejected() -> None:
    deep = "[" * 300 + "]" * 300
    snapshot = parse('[TOOL_CALLS]bash[ARGS]{"deep":' + deep + "}")
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_oversized_integer_is_a_parser_error_not_an_exception() -> None:
    digits = "9" * 4301
    snapshot = parse('[TOOL_CALLS]x[ARGS]{"n":' + digits + "}")
    assert snapshot.state == "ERROR"
    assert snapshot.error is not None
    assert snapshot.calls == ()


def test_valid_nesting_under_limit_is_accepted() -> None:
    nested = "[" * 100 + "]" * 100
    snapshot = parse('[TOOL_CALLS]bash[ARGS]{"deep":' + nested + "}")
    assert snapshot.state == "DONE", snapshot.error


def test_surrogate_pair_decodes_to_astral_character() -> None:
    snapshot = parse('[TOOL_CALLS]bash[ARGS]{"emoji":"\\ud83d\\ude00"}')
    assert snapshot.state == "DONE", snapshot.error
    assert dict(calls_of(snapshot)[0][1]) == {"emoji": "\U0001f600"}


def test_lone_surrogate_becomes_replacement_character() -> None:
    snapshot = parse('[TOOL_CALLS]bash[ARGS]{"bad":"\\ud800"}')
    assert snapshot.state == "DONE", snapshot.error
    assert dict(calls_of(snapshot)[0][1]) == {"bad": "\ufffd"}


def test_malformed_second_call_clears_the_whole_group() -> None:
    snapshot = parse(SINGLE + '[TOOL_CALLS]edit[ARGS]{"path":')
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()
    assert "JSON object" in (snapshot.error or "")


def test_prose_after_calls_clears_the_whole_group() -> None:
    snapshot = parse(TWO + " trailing prose")
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_missing_eos_is_an_error_not_a_call() -> None:
    snapshot = parse(TWO, end_of_turn=False)
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()
    assert snapshot.error == "missing end of turn after tool call"


def test_complete_call_with_true_eos_commits() -> None:
    snapshot = parse(SINGLE, end_of_turn=True)
    assert snapshot.state == "DONE"
    assert calls_of(snapshot) == [("read", {"path": "README.md"}, SINGLE)]


def test_empty_name_is_rejected() -> None:
    snapshot = parse("[TOOL_CALLS][ARGS]{}")
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_missing_args_marker_is_rejected() -> None:
    snapshot = parse('[TOOL_CALLS]read{"path":"README.md"}')
    assert snapshot.state == "ERROR"
    assert snapshot.calls == ()


def test_tool_calls_inside_thinking_is_a_clear_error() -> None:
    parser = make_parser(mistral_info())
    snapshot = parser.feed(b"[THINK]")
    assert snapshot.in_think
    snapshot = parser.feed(b"[TOOL_CALLS]read[ARGS]{}")
    assert snapshot.state == "ERROR"
    assert snapshot.dsml_in_think
    assert snapshot.calls == ()


def test_partial_opening_marker_is_ordinary_text() -> None:
    snapshot = parse("[TOOL_CALL", end_of_turn=False)
    assert snapshot.state == "SEARCH"
    assert snapshot.calls == ()
    assert snapshot.error is None


def test_error_is_terminal_and_stable() -> None:
    parser = make_parser(mistral_info())
    parser.feed(b'[TOOL_CALLS]read[ARGS]{"a":1,"a":2}')
    finished = parser.finish(end_of_turn=True)
    assert finished.state == "ERROR"
    second = parser.feed(b"[TOOL_CALLS]write[ARGS]{}")
    assert second.state == "ERROR"
    assert second == parser.finish(end_of_turn=True)


def test_parser_forks_with_markers_and_raw_state() -> None:
    parser = make_parser(mistral_info())
    parser.feed(SINGLE.encode())
    fork = parser.fork()
    assert isinstance(fork, Mistral)
    assert fork.think_open == b"[THINK]"
    assert fork.think_close == b"[/THINK]"
    assert fork.feed(b"").state == "STRUCTURAL"
    assert fork.finish(end_of_turn=True).state == "DONE"
    assert calls_of(fork.finish(end_of_turn=True)) == [("read", {"path": "README.md"}, SINGLE)]


def test_mistral_never_requests_structural_greedy_sampling() -> None:
    parser = make_parser(mistral_info())
    assert not parser.wants_greedy_sampling()
    parser.feed(b"[TOOL_CALLS]read[ARGS]{")
    assert not parser.wants_greedy_sampling()
    parser.feed(b'"path":"README.md"}')
    assert not parser.wants_greedy_sampling()
