"""Exercise the real Hermes runtime parser/decoder against authority fixtures."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai.messages import ModelRequest, TextPart, ThinkingPart, ToolCallPart, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative
from ds4py._native.fake_chat import tokenize_rendered
from ds4py.engine.sampling import SamplingPolicy
from ds4py.engine.tool_syntax import make_parser
from ds4py.engine.tool_syntax.hermes import Hermes, repair_hermes_quotes
from ds4py.model import DS4Model, ResponseTerminalError
from tests import mellum_fixtures as fixtures

HERMES_FIXTURES = fixtures.load_hermes()
CALL_FIXTURES = HERMES_FIXTURES["call_fixtures"]
TOOL_SYNTAX_HERMES = json.loads((Path(__file__).parents[1] / "fixtures" / "tool_syntax" / "hermes.json").read_text())


def _script(text: str) -> Any:
    tokens = tuple(tokenize_rendered(text))

    def script(prompt: Any, generated: Any) -> int:
        return tokens[len(generated)] if len(generated) < len(tokens) else FAKE_EOS

    return script


def _error_kind(snapshot: Any) -> str:
    error = snapshot.error or ""
    if "NUL" in error:
        return "nul"
    if "escape" in error.lower():
        return "invalid_escape"
    return "invalid_json"


def decode(engine: Any, tokens: Any) -> str:
    return b"".join(engine.token_text(token) for token in tokens).decode()


def _calls(snapshot: Any) -> list[dict[str, Any]]:
    return [{"name": call.name, "arguments": dict(call.args)} for call in snapshot.calls]


def _expected_raws(fixture: dict[str, Any]) -> list[str]:
    raws: list[str] = []
    current: list[str] = []
    for segment in fixture["segments"]:
        if segment["kind"] == "trusted" and segment["text"] == "<tool_call>":
            current = [segment["text"]]
        elif current:
            current.append(segment["text"])
            if segment["kind"] == "trusted" and segment["text"] == "</tool_call>":
                raws.append("".join(current))
                current = []
    return raws


@pytest.mark.parametrize("chunk_size", [1, 7, 4096], ids=lambda size: f"chunk-{size}")
@pytest.mark.parametrize("fixture", CALL_FIXTURES, ids=lambda item: item["id"])
def test_authority_hermes_fixtures_parse_incrementally(fixture: dict[str, Any], chunk_size: int) -> None:
    data = fixture["raw"].encode()
    parser = make_parser(fixtures.mellum_info())
    assert isinstance(parser, Hermes)
    for offset in range(0, len(data), chunk_size):
        parser.feed(data[offset : offset + chunk_size])
    snapshot = parser.finish()
    if fixture["outcome"] == "calls":
        assert snapshot.state == "DONE", snapshot.error
        assert _calls(snapshot) == fixture["calls"]
        assert [call.raw for call in snapshot.calls] == _expected_raws(fixture)
    else:
        assert snapshot.state == "ERROR"
        assert snapshot.calls == ()
        assert _error_kind(snapshot) == fixture["error_kind"]


@pytest.mark.parametrize("fixture", CALL_FIXTURES, ids=lambda item: item["id"])
def test_authority_hermes_repair_paths_match(fixture: dict[str, Any]) -> None:
    repair = fixture["repair"]
    if repair is None:
        return
    payload = next(segment["text"] for segment in fixture["segments"] if segment["kind"] == "payload")
    assert repair_hermes_quotes(payload) == repair["repaired_body"]


@pytest.mark.parametrize("fixture", CALL_FIXTURES, ids=lambda item: item["id"])
def test_authority_hermes_fixtures_decode_through_runtime_model(fixture: dict[str, Any]) -> None:
    engine = ds4py.open(
        "f.gguf",
        ctx=8192,
        think=ThinkMode.HIGH,
        native=FakeNative(info=fixtures.mellum_info(), script=_script(fixture["raw"])),
    )
    try:
        session = engine.session()
        model = DS4Model(session, sampling=SamplingPolicy(seed=1))
        request = ModelRequest([UserPromptPart("Use the tool.")])
        raised: list[ResponseTerminalError] = []
        response = None

        async def run() -> None:
            nonlocal response
            async with model.request_stream([request], None, ModelRequestParameters()) as stream:
                try:
                    async for _ in stream:
                        pass
                except ResponseTerminalError as error:
                    raised.append(error)
                response = stream.get()

        asyncio.run(run())
        if fixture["outcome"] == "calls":
            assert not raised
            assert response is not None
            assert response.finish_reason == "tool_call"
            parts = [part for part in response.parts if isinstance(part, ToolCallPart)]
            assert [{"name": part.tool_name, "arguments": part.args} for part in parts] == fixture["calls"]
            assert [cast("str", (part.provider_details or {})["ds4py.raw"]) for part in parts] == _expected_raws(
                fixture
            )
        else:
            assert len(raised) == 1
            assert raised[0].reason == "parser_error"
            assert not any(isinstance(part, ToolCallPart) for part in (response.parts if response else []))
            assert decode(engine, session.transcript.tokens).endswith("<|im_end|>\n")
    finally:
        engine.close()


def test_hermes_literal_think_markers_inside_arguments_stay_payload() -> None:
    fixture = next(case for case in TOOL_SYNTAX_HERMES if case["source"] == "markers_inside_strings")
    engine = ds4py.open(
        "f.gguf",
        ctx=8192,
        think=ThinkMode.HIGH,
        native=FakeNative(info=fixtures.mellum_info(), script=_script(fixture["input"])),
    )
    try:
        session = engine.session()
        model = DS4Model(session, sampling=SamplingPolicy(seed=1))
        request = ModelRequest([UserPromptPart("Write the markers.")])
        response = None

        async def run() -> None:
            nonlocal response
            async with model.request_stream([request], None, ModelRequestParameters()) as stream:
                async for _ in stream:
                    pass
                response = stream.get()

        asyncio.run(run())
        assert response is not None
        assert response.finish_reason == "tool_call"
        parts = [part for part in response.parts if isinstance(part, ToolCallPart)]
        assert len(parts) == 1
        assert parts[0].tool_name == fixture["calls"][0]["name"]
        assert parts[0].args == fixture["calls"][0]["args"]
        assert not any(isinstance(part, ThinkingPart) for part in response.parts)
        assert not any(isinstance(part, TextPart) and "<think>" in part.content for part in response.parts)
    finally:
        engine.close()
