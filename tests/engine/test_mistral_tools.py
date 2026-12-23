"""Mistral 5 native tool calls: renderer, history, prompt, decode, and compaction."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart

import ds4py
from ds4py import ThinkMode
from ds4py._native.fake import FAKE_EOS, FakeNative
from ds4py._native.fake_chat import SPECIAL_TOKENS, special_token_text, tokenize_rendered
from ds4py._native.protocol import EngineConfig
from ds4py.binding import MessageBinder
from ds4py.engine.decode import GenerateJob, generate
from ds4py.engine.events import Stopped, TextDelta, ToolCalls
from ds4py.engine.pause import ControlSpan
from ds4py.engine.prompt import PromptBuilder
from ds4py.engine.sampling import Rng, SamplingPolicy
from ds4py.engine.stream import RoundStream
from ds4py.engine.tool_prompt import ToolDefinition
from ds4py.engine.tool_syntax import make_parser
from ds4py.engine.tool_syntax.render import render_tool_call
from ds4py.engine.transcript import Transcript
from ds4py.engine.worker import EngineWorker, SyncJob


def mistral_info() -> Any:
    return replace(
        FakeNative()._info,
        family="mistral5",
        is_mistral5=True,
        model_id=8,
        mistral5_model_id="mistral-5-nano",
    )


def fake_engine(*, think: Any = ThinkMode.NONE, ctx: Any = 8192) -> Any:
    return ds4py.open("f.gguf", ctx=ctx, think=think, native=FakeNative(info=mistral_info()))


def decode(engine: Any, tokens: Any) -> bytes:
    return b"".join(engine.token_text(token) for token in tokens)


# --- Canonical renderer -------------------------------------------------------


def test_render_tool_call_produces_adjacent_stanza() -> None:
    assert render_tool_call("mistral5", "read", {"path": "README.md"}) == '[TOOL_CALLS]read[ARGS]{"path":"README.md"}'


def test_render_tool_call_renders_empty_args() -> None:
    assert render_tool_call("mistral5", "read", {}) == "[TOOL_CALLS]read[ARGS]{}"


def test_render_tool_call_renders_typed_args() -> None:
    rendered = render_tool_call(
        "mistral5",
        "bash",
        {"command": "ls", "refresh_sec": 2, "whole": True, "null": None, "arr": [1, "two"]},
    )
    assert rendered == '[TOOL_CALLS]bash[ARGS]{"command":"ls","refresh_sec":2,"whole":true,"null":null,"arr":[1,"two"]}'


def test_render_tool_call_preserves_unicode() -> None:
    assert render_tool_call("mistral5", "edit", {"text": "Edit ✓"}) == '[TOOL_CALLS]edit[ARGS]{"text":"Edit ✓"}'


@pytest.mark.parametrize("name", ["", "bad name", "bad[name", "bad\tname"])
def test_render_tool_call_rejects_unrepresentable_names(name: str) -> None:
    with pytest.raises(ValueError, match="cannot preserve"):
        render_tool_call("mistral5", name, {"x": "y"})


def test_render_tool_call_rejects_nul() -> None:
    with pytest.raises(ValueError, match="NUL"):
        render_tool_call("mistral5", "read", {"path": "a\x00b"})


def test_render_tool_call_rejects_nul_in_nested_key() -> None:
    with pytest.raises(ValueError, match="NUL"):
        render_tool_call("mistral5", "read", {"outer": [{"bad\x00key": 1}]})


def test_render_tool_call_round_trips_through_parser() -> None:
    args = {"path": "a.py", "content": "echo [TOOL_CALLS] [ARGS]\n", "count": 3, "ok": True}
    rendered = render_tool_call("mistral5", "write", args)
    parser = make_parser(mistral_info())
    parser.feed(rendered.encode())
    snapshot = parser.finish(end_of_turn=True)
    assert snapshot.state == "DONE", snapshot.error
    assert [(c.name, dict(c.args), c.raw) for c in snapshot.calls] == [("write", args, rendered)]


# --- History rendering keeps the payload plain --------------------------------


def test_restored_mistral_tool_call_keeps_payload_plain() -> None:
    args = {"command": 'echo "[TOOL_CALLS] [ARGS]"\n'}
    response = ModelResponse([ToolCallPart("bash", args, tool_call_id="call-1")])
    with fake_engine() as engine:
        session = engine.session()
        MessageBinder(session).prepare([response])
        assistant = next(s for s in session.transcript.segments if s.kind == "assistant")
        tokens = session.transcript.tokens[assistant.start : assistant.end]
        text = decode(engine, tokens).decode()
        assert text == render_tool_call("mistral5", "bash", args)
        # The delimiters are trusted tokens; the payload stays plain bytes, so
        # the inner [TOOL_CALLS]/[ARGS] inside the JSON string are not tokens.
        assert tokens.count(SPECIAL_TOKENS["[TOOL_CALLS]"]) == 1
        assert tokens.count(SPECIAL_TOKENS["[ARGS]"]) == 1
        snapshot = make_parser(mistral_info())
        snapshot.feed(decode(engine, tokens))
        finished = snapshot.finish(end_of_turn=True)
        assert finished.state == "DONE", finished.error
        assert dict(finished.calls[0].args) == args


def test_restored_mistral_adjacent_calls_round_trip() -> None:
    response = ModelResponse(
        [
            ToolCallPart("first", {"value": "one"}, tool_call_id="one"),
            ToolCallPart("second", {"value": "two"}, tool_call_id="two"),
        ]
    )
    with fake_engine() as engine:
        session = engine.session()
        MessageBinder(session).prepare([response])
        assistant = next(s for s in session.transcript.segments if s.kind == "assistant")
        tokens = session.transcript.tokens[assistant.start : assistant.end]
        text = decode(engine, tokens).decode()
        assert text == ('[TOOL_CALLS]first[ARGS]{"value":"one"}[TOOL_CALLS]second[ARGS]{"value":"two"}')
        snapshot = make_parser(mistral_info())
        snapshot.feed(decode(engine, tokens))
        finished = snapshot.finish(end_of_turn=True)
        assert [c.name for c in finished.calls] == ["first", "second"]
        assert [dict(c.args) for c in finished.calls] == [{"value": "one"}, {"value": "two"}]


def test_sampled_mistral_raw_call_is_preserved() -> None:
    raw = '[TOOL_CALLS]read[ARGS]{ "path" : "a.py" }'
    response = ModelResponse(
        [ToolCallPart("ignored", {}, provider_details={"ds4py.raw": raw}, tool_call_id="one")],
        metadata={"ds4.source": "sampled"},
    )
    with fake_engine() as engine:
        session = engine.session()
        MessageBinder(session).prepare([response])
        assistant = next(s for s in session.transcript.segments if s.kind == "assistant")
        text = decode(engine, session.transcript.tokens[assistant.start : assistant.end]).decode()
        assert text == raw
        snapshot = make_parser(mistral_info())
        snapshot.feed(text.encode())
        finished = snapshot.finish(end_of_turn=True)
        assert finished.state == "DONE", finished.error
        assert finished.calls[0].name == "read"
        assert finished.calls[0].raw == raw
        assert dict(finished.calls[0].args) == {"path": "a.py"}


# --- Tool prompt [AVAILABLE_TOOLS] JSON array ---------------------------------


def test_mistral_available_tools_is_a_plain_json_array() -> None:
    definitions = [ToolDefinition("read", "Read a file.", {"type": "object"})]
    with fake_engine() as engine:
        tokens = PromptBuilder(engine)._tool_tokens(definitions)
        text = decode(engine, tokens).decode()
    assert text.startswith("[AVAILABLE_TOOLS][")
    assert text.endswith("][/AVAILABLE_TOOLS]")
    assert text == (
        '[AVAILABLE_TOOLS][{"type":"function","function":'
        '{"name":"read","description":"Read a file.","parameters":{"type":"object"}}}]'
        "[/AVAILABLE_TOOLS]"
    )
    assert tokens.count(SPECIAL_TOKENS["[AVAILABLE_TOOLS]"]) == 1
    assert tokens.count(SPECIAL_TOKENS["[/AVAILABLE_TOOLS]"]) == 1


# --- Tool results grouped in one [TOOL_RESULTS] -------------------------------


def test_mistral_tool_results_grouped_with_headers() -> None:
    request = ModelRequest(
        [
            ToolReturnPart("read", "first\n\nline", tool_call_id="one"),
            ToolReturnPart("bash", "second", tool_call_id="two"),
        ]
    )
    with fake_engine() as engine:
        session = engine.session()
        MessageBinder(session).prepare([request])
        tool = next(s for s in session.transcript.segments if s.kind == "tool")
        text = decode(engine, session.transcript.tokens[tool.start : tool.end]).decode()
        assert text == (
            "[TOOL_RESULTS]Tool result 1 (read):\nfirst\n\nline\n\nTool result 2 (bash):\nsecond[/TOOL_RESULTS]"
        )
        assert text.count("[TOOL_RESULTS]") == 1
        assert text.count("[/TOOL_RESULTS]") == 1


# --- Native decode: EOS identity ---------------------------------------------


def scripted(tokens: Any) -> Any:
    tokens = tuple(tokens)
    return lambda prompt, generated: tokens[len(generated)] if len(generated) < len(tokens) else FAKE_EOS


def native_for(text: str) -> FakeNative:
    return FakeNative(info=mistral_info(), script=scripted(tokenize_rendered(text)))


@pytest.fixture
def workers() -> Iterator[Any]:
    created = []
    yield created
    for worker in created:
        worker.close()


def run_native(
    workers: Any,
    native: Any,
    *,
    max_tokens: Any = 1000,
    ctx: Any = 1024,
    think: Any = ThinkMode.NONE,
    policy: Any = None,
) -> Any:
    worker = EngineWorker(native, EngineConfig(Path("f"), ctx=ctx))
    workers.append(worker)
    transcript = Transcript()
    transcript.append([5, 6], "user")
    list(worker.submit(SyncJob((5, 6))))
    stream = RoundStream(worker.info, think)
    job = GenerateJob(
        policy or SamplingPolicy(),
        Rng(1),
        max_tokens,
        transcript,
        think_mode=think,
        stream=stream,
        control=stream.control,
    )
    events = list(worker.submit(job))
    return events, transcript, stream, worker


def event_calls(events: Any) -> Any:
    return [event for event in events if isinstance(event, ToolCalls)]


MISTRAL_CALL = '[TOOL_CALLS]read[ARGS]{"path":"README.md"}'


def test_mistral_tool_call_commits_only_on_true_eos(workers: Any) -> None:
    events, _, stream, _ = run_native(workers, native_for(MISTRAL_CALL))
    calls = event_calls(events)
    assert events[-1] == Stopped("tool_call_complete")
    assert len(calls) == 1
    assert calls[0].calls[0].name == "read"
    assert dict(calls[0].calls[0].args) == {"path": "README.md"}
    assert stream.finalized and not stream.parser.wants_greedy_sampling()


def test_mistral_max_tokens_cannot_commit_calls(workers: Any) -> None:
    ids = tokenize_rendered(MISTRAL_CALL)
    events, _, stream, _ = run_native(workers, native_for(MISTRAL_CALL), max_tokens=len(ids))
    assert events[-1] == Stopped("parser_error")
    assert event_calls(events) == []
    assert stream.snapshot.state == "ERROR"
    assert stream.snapshot.error == "missing end of turn after tool call"


def test_mistral_adjacent_calls_stop_and_emit(workers: Any) -> None:
    text = MISTRAL_CALL + '[TOOL_CALLS]bash[ARGS]{"command":"ls"}'
    events, _, _, _ = run_native(workers, native_for(text))
    assert events[-1] == Stopped("tool_call_complete")
    calls = event_calls(events)
    assert [c.name for c in calls[0].calls] == ["read", "bash"]


def test_mistral_structural_tokens_do_not_force_greedy(workers: Any) -> None:
    policy = SamplingPolicy(temperature=0.6, top_k=4, top_p=0.9, min_p=0.03)
    events, _, _, worker = run_native(workers, native_for(MISTRAL_CALL), policy=policy)
    samples = worker.call(lambda e, s: s.samples).result()
    assert events[-1] == Stopped("tool_call_complete")
    assert all(sample == (0.6, 4, 0.9, 0.03) for sample in samples)


def test_mistral_prose_before_call_is_emitted(workers: Any) -> None:
    events, _, _, _ = run_native(workers, native_for("I will read it.\n" + MISTRAL_CALL))
    assert events[-1] == Stopped("tool_call_complete")
    text = "".join(event.text for event in events if isinstance(event, TextDelta))
    assert "I will read it." in text


def test_mistral_thinking_before_call_is_allowed(workers: Any) -> None:
    events, _, _, _ = run_native(workers, native_for("[THINK]reasoning[/THINK]" + MISTRAL_CALL), think=ThinkMode.HIGH)
    assert events[-1] == Stopped("tool_call_complete")
    assert len(event_calls(events)) == 1


def plain_tokens(text: str) -> list[int]:
    """Spell text with ordinary byte tokens, never a dedicated control token."""
    return [byte + 1 for byte in text.encode()]


def display(events: Any, *, thinking: bool) -> Any:
    return "".join(event.text for event in events if isinstance(event, TextDelta) and event.thinking is thinking)


def test_mistral_quoted_markers_in_answer_are_text(workers: Any) -> None:
    text = "Use `[TOOL_CALLS]name[ARGS]{}`, `[THINK]` or `[/THINK]`."
    native = FakeNative(info=mistral_info(), script=scripted(plain_tokens(text)))
    events, _, stream, _ = run_native(workers, native)
    assert events[-1] == Stopped("stop_token")
    assert event_calls(events) == []
    assert display(events, thinking=False) == text
    assert not stream.snapshot.in_think


def test_mistral_quoted_markers_in_thinking_do_not_block_a_real_call(workers: Any) -> None:
    quoted = "write [TOOL_CALLS]x[ARGS]{} and [/THINK] verbatim"
    script = scripted(
        tokenize_rendered("[THINK]") + plain_tokens(quoted) + tokenize_rendered("[/THINK]" + MISTRAL_CALL)
    )
    events, _, _, _ = run_native(workers, FakeNative(info=mistral_info(), script=script), think=ThinkMode.HIGH)
    assert events[-1] == Stopped("tool_call_complete")
    assert [call.name for call in event_calls(events)[0].calls] == ["read"]
    assert display(events, thinking=True) == quoted


def test_mistral_quoted_marker_text_still_matches_stop_sequences() -> None:
    stream = RoundStream(mistral_info(), ThinkMode.NONE, control=ControlSpan((b"[ARGS]",)))
    for token in plain_tokens("see [ARGS]"):
        stream.observe(token, token_bytes(token), lambda event: None)
    assert stream.stop_sequence == b"[ARGS]"


def test_mistral_stream_rejects_dsml_markup_in_ordinary_answer(workers: Any) -> None:
    text = "<｜DSML｜tool_calls>"
    native = FakeNative(info=mistral_info(), script=scripted(plain_tokens(text)))
    events, _, stream, _ = run_native(workers, native)
    assert events[-1] == Stopped("parser_error")
    assert event_calls(events) == []
    assert stream.snapshot.state == "ERROR"
    assert stream.snapshot.error == "DSML markup outside a valid tool_calls block"


def test_mistral_stream_rejects_dsml_markup_in_thinking(workers: Any) -> None:
    text = "safe <｜DSML｜tool_calls>"
    script = scripted(tokenize_rendered("[THINK]") + plain_tokens(text) + tokenize_rendered("[/THINK]"))
    events, _, stream, _ = run_native(workers, FakeNative(info=mistral_info(), script=script), think=ThinkMode.HIGH)
    assert events[-1] == Stopped("parser_error")
    assert event_calls(events) == []
    assert stream.snapshot.state == "ERROR"
    assert stream.snapshot.dsml_in_think
    assert stream.snapshot.error is not None
    assert "inside [THINK][/THINK]" in stream.snapshot.error


def test_mistral_tool_calls_inside_thinking_are_an_error(workers: Any) -> None:
    events, _, _, _ = run_native(workers, native_for("[THINK]" + MISTRAL_CALL), think=ThinkMode.HIGH)
    assert events[-1] == Stopped("parser_error")
    assert event_calls(events) == []


def test_mistral_malformed_second_call_clears_group(workers: Any) -> None:
    text = MISTRAL_CALL + '[TOOL_CALLS]edit[ARGS]{"path":'
    events, _, _, _ = run_native(workers, native_for(text))
    assert events[-1] == Stopped("parser_error")
    assert event_calls(events) == []


def token_bytes(token: int) -> bytes:
    special = special_token_text(token)
    return special if special is not None else bytes([token - 1])


class _ThinkControlEngine:
    """Engine where a think-control token (id 7) is a non-EOS stop."""

    def __init__(self) -> None:
        self._info = mistral_info()

    def info(self) -> Any:
        return self._info

    def is_stop_for_think_mode(self, token: int, mode: int) -> bool:
        return token in (0, 7)

    def eos(self) -> int:
        return 0

    def token_text(self, token: int) -> bytes:
        if token == 7:
            return b"[/THINK]"
        if token == 0:
            return b"</s>"
        return token_bytes(token)


class _ThinkControlSession:
    def __init__(self, tokens: Any) -> None:
        self.tokens: list[int] = [int(token) for token in tokens]
        self.seen: list[int] = []

    def ctx(self) -> int:
        return 200

    def pos(self) -> int:
        return 10

    def sample(self, *args: Any) -> int:
        return self.tokens.pop(0)

    def eval(self, token: int) -> None:
        self.seen.append(token)

    def begin_sampling(self, presence_penalty: float) -> None:
        pass

    def note_output(self, token: int) -> None:
        pass


def test_non_eos_think_control_stop_does_not_commit_mistral_calls() -> None:
    call_ids = tokenize_rendered(MISTRAL_CALL)
    transcript = Transcript()
    stream = RoundStream(_ThinkControlEngine().info(), ThinkMode.NONE)
    reason = generate(
        cast("Any", _ThinkControlEngine()),
        cast("Any", _ThinkControlSession([*call_ids, 7])),
        GenerateJob(
            SamplingPolicy(),
            Rng(1),
            1000,
            transcript,
            think_mode=ThinkMode.NONE,
            stream=stream,
            control=stream.control,
        ),
        cancelled=lambda: False,
        emit=lambda event: None,
    )
    assert reason == "parser_error"
    assert stream.snapshot.state == "ERROR"
    assert stream.snapshot.error == "missing end of turn after tool call"


def test_mistral_cancellation_mid_stanza_discards_the_partial_call() -> None:
    ids = tokenize_rendered('[TOOL_CALLS]read[ARGS]{"path":"README')
    transcript = Transcript()
    stream = RoundStream(_ThinkControlEngine().info(), ThinkMode.NONE)
    remaining = iter([False] * len(ids) + [True])
    events: list[Any] = []
    reason = generate(
        cast("Any", _ThinkControlEngine()),
        cast("Any", _ThinkControlSession(ids)),
        GenerateJob(
            SamplingPolicy(),
            Rng(1),
            1000,
            transcript,
            think_mode=ThinkMode.NONE,
            stream=stream,
            control=stream.control,
        ),
        cancelled=lambda: next(remaining, True),
        emit=events.append,
    )
    assert reason == "interrupted"
    assert not stream.finalized
    assert stream.snapshot.state == "STRUCTURAL"
    assert event_calls(events) == []


def _observe_tokens(stream: Any, tokens: list[int], events: list[Any]) -> None:
    for token in tokens:
        stream.observe(token, token_bytes(token), events.append)


def _finish_stream(stream: Any, events: list[Any]) -> None:
    stream.finalize(parser=True, end_of_turn=True, emit=events.append)
    stream.emit_calls(events.append)


def test_mistral_round_stream_fork_matches_uninterrupted_reference() -> None:
    data = tokenize_rendered("before " + MISTRAL_CALL)
    reference = RoundStream(mistral_info(), ThinkMode.NONE)
    reference_events: list[Any] = []
    _observe_tokens(reference, data, reference_events)
    _finish_stream(reference, reference_events)
    assert reference.snapshot.state == "DONE"

    stream = RoundStream(mistral_info(), ThinkMode.NONE)
    events: list[Any] = []
    _observe_tokens(stream, data[:16], events)
    captured = stream.capture()
    fork = stream.fork()
    fork_events = list(events)
    _observe_tokens(fork, data[16:], fork_events)
    _finish_stream(fork, fork_events)

    assert fork.snapshot == reference.snapshot
    assert fork.sampled_tokens == reference.sampled_tokens
    assert fork_events == reference_events

    # Replay: restoring the captured prefix must match the uninterrupted run.
    stream.restore(captured)
    replay_events = list(events)
    _observe_tokens(stream, data[16:], replay_events)
    _finish_stream(stream, replay_events)
    assert stream.snapshot == reference.snapshot
    assert stream.sampled_tokens == reference.sampled_tokens
    assert replay_events == reference_events


def test_mistral_large_write_content_round_trips_exactly() -> None:
    content = "".join(f"line {index}\n" for index in range(2000))
    args = {"path": "/tmp/big.txt", "content": content}
    rendered = render_tool_call("mistral5", "write_file", args)
    parser = make_parser(mistral_info())
    parser.feed(rendered.encode())
    snapshot = parser.finish(end_of_turn=True)
    assert snapshot.state == "DONE", snapshot.error
    assert len(snapshot.calls) == 1
    assert snapshot.calls[0].name == "write_file"
    assert dict(snapshot.calls[0].args) == args
    assert snapshot.calls[0].raw == rendered


def test_mistral_large_edit_string_with_delimiters_round_trips() -> None:
    old_text = "before [TOOL_CALLS] [ARGS] " + "x" * 5000
    new_text = "after </s> [TOOL_RESULTS] " + "y" * 5000
    args = {"path": "/tmp/a.py", "old_string": old_text, "new_string": new_text}
    rendered = render_tool_call("mistral5", "edit", args)
    parser = make_parser(mistral_info())
    for byte in rendered.encode():
        parser.feed(bytes([byte]))
    snapshot = parser.finish(end_of_turn=True)
    assert snapshot.state == "DONE", snapshot.error
    assert dict(snapshot.calls[0].args) == args
