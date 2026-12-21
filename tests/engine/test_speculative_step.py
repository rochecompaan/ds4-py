import io
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast, override

import pytest

import ds4py
from ds4py._native.fake import FAKE_EOS, FakeNative, reply
from ds4py._native.fake_chat import tokenize_rendered
from ds4py._native.protocol import EngineConfig, SessionHandle, SyncStatus, ThinkMode
from ds4py.engine.decode import GenerateJob, PlainStep, SpeculativeStep, generate
from ds4py.engine.events import ReserveReached, Stopped, Token
from ds4py.engine.pause import ControlSpan
from ds4py.engine.sampling import Rng, SamplingPolicy
from ds4py.engine.stream import RoundStream
from ds4py.engine.transcript import Transcript
from ds4py.engine.worker import EngineWorker, SyncJob
from ds4py.errors import EngineError, WorkerPoisonedError


def native_for(
    *,
    mtp_draft_tokens: int = 3,
    has_speculative: bool = True,
    speculative: Any = None,
    script: Any = None,
) -> FakeNative:
    info = replace(
        FakeNative()._info,
        mtp_draft_tokens=mtp_draft_tokens,
        has_speculative=has_speculative,
    )
    return FakeNative(
        info=info,
        speculative=speculative,
        script=script if script is not None else reply(b"ok"),
    )


def mistral_native_for(
    *,
    mtp_draft_tokens: int = 3,
    speculative: Any = None,
    script: Any = None,
) -> FakeNative:
    info = replace(
        FakeNative()._info,
        family="mistral5",
        is_mistral5=True,
        model_id=8,
        mistral5_model_id="mistral-5-nano",
        mtp_draft_tokens=mtp_draft_tokens,
        has_speculative=True,
    )
    return FakeNative(
        info=info,
        speculative=speculative,
        script=script if script is not None else reply(b"ok"),
    )


def run(
    native: FakeNative,
    *,
    mtp: bool,
    max_tokens: int = 1,
    hook: bool = False,
    ctx: int = 1000,
    hooks: tuple[Any, ...] = (),
    chat: bool = False,
    think: int = ThinkMode.HIGH,
) -> tuple[list[Any], Any]:
    with ds4py.open("f.gguf", native=native, mtp=mtp, ctx=ctx, think=think) as engine:
        session = engine.session()
        if chat:
            session.append_user("hi")
        else:
            session.append_tokens([5, 6], "user")
        if hook:
            session.add_logits_hook(lambda view: None)
        for item in hooks:
            session.add_logits_hook(item)
        events = list(session.run_round(max_tokens=max_tokens))
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
    return events, calls


def test_default_off_never_calls_speculative_eval() -> None:
    def speculative(*args: Any) -> None:
        raise AssertionError("speculative eval called")

    _, calls = run(native_for(speculative=speculative), mtp=False)
    assert not any(call[0] == "eval_speculative" for call in calls)


def test_external_mtp_default_off_and_reopen_do_not_share_fake_info() -> None:
    native = native_for(mtp_draft_tokens=7)
    with ds4py.open(
        "f.gguf",
        native=native,
        mtp=False,
        mtp_path="external.gguf",
        mtp_draft_tokens=7,
    ) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        list(session.run_round(max_tokens=1))
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
        assert not any(call[0] == "eval_speculative" for call in calls)
    _, calls = run(native, mtp=True)
    assert any(call[0] == "eval_speculative" for call in calls)


def test_supported_mtp_selects_speculative_step() -> None:
    _, calls = run(native_for(), mtp=True)
    assert [call[0] for call in calls].count("eval_speculative") == 1


def test_missing_speculative_symbol_never_selects_step() -> None:
    _, calls = run(native_for(has_speculative=False), mtp=True)
    assert not any(call[0] == "eval_speculative" for call in calls)


def test_draft_capacity_one_keeps_plain_step() -> None:
    _, calls = run(native_for(mtp_draft_tokens=1), mtp=True)
    assert not any(call[0] == "eval_speculative" for call in calls)


def test_logits_hooks_force_plain_step() -> None:
    _, calls = run(native_for(), mtp=True, hook=True)
    assert not any(call[0] == "eval_speculative" for call in calls)


class CooperativeThinkHook:
    def __init__(self) -> None:
        self.calls = 0
        self.predicate_calls = 0
        self.predicates = []

    def __call__(self, view: Any) -> None:
        self.calls += 1

    def requires_plain_decode(self, *, in_think: bool) -> bool:
        self.predicate_calls += 1
        self.predicates.append(in_think)
        return in_think


def test_cooperative_hook_outside_think_allows_speculative_chat() -> None:
    hook = CooperativeThinkHook()
    _, calls = run(native_for(), mtp=True, max_tokens=2, hooks=(hook,), chat=True, think=ThinkMode.NONE)
    assert any(call[0] == "eval_speculative" for call in calls)
    assert hook.calls >= 1


def test_cooperative_hook_keeps_raw_rounds_plain() -> None:
    hook = CooperativeThinkHook()
    _, calls = run(native_for(), mtp=True, max_tokens=2, hooks=(hook,))
    assert not any(call[0] == "eval_speculative" for call in calls)


def test_mixed_cooperative_and_opaque_hooks_stay_plain() -> None:
    hook = CooperativeThinkHook()
    _, calls = run(native_for(), mtp=True, max_tokens=2, hooks=(hook, lambda view: None), chat=True)
    assert not any(call[0] == "eval_speculative" for call in calls)


def test_cooperative_hook_switches_from_plain_to_speculative_after_think_close() -> None:
    tokens = [*tokenize_rendered("a"), *tokenize_rendered("</think>"), *tokenize_rendered("bc"), FAKE_EOS]
    host_samples = iter([tokens[0], tokens[1], tokens[2], FAKE_EOS])

    def script(prompt: Any, generated: Any) -> int:
        return next(host_samples)

    native = native_for(script=script, speculative=lambda first, *args: [first, first + 1])
    native._info = replace(native._info, family="qwen", is_qwen4=True)
    hook = CooperativeThinkHook()
    _, calls = run(native, mtp=True, max_tokens=4, hooks=(hook,), chat=True)
    names = [call[0] for call in calls]
    assert "eval_speculative" in names
    eval_speculative = names.index("eval_speculative")
    assert len([name for name in names[:eval_speculative] if name == "eval"]) >= 2


def test_cooperative_hook_rewinds_block_that_opens_think() -> None:
    tokens = [*tokenize_rendered("</think>a<think>b"), FAKE_EOS]
    host_samples = iter([tokens[0], tokens[1], tokens[-2], FAKE_EOS])

    def script(prompt: Any, generated: Any) -> int:
        return next(host_samples)

    native = native_for(script=script, speculative=lambda *args: list(tokens[1:-1]))
    native._info = replace(native._info, family="qwen", is_qwen4=True)
    hook = CooperativeThinkHook()
    with ds4py.open("f.gguf", native=native, mtp=True, ctx=1000) as engine:
        session = engine.session()
        session.append_user("hi")
        session.add_logits_hook(hook)
        events = list(session.run_round(max_tokens=10))
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()

    assert [event.id for event in events if isinstance(event, Token)] == tokens[:-1]
    speculative_index = next(i for i, call in enumerate(calls) if call[0] == "eval_speculative")
    # The think opener (tokens[2]) is block token 1. The step rewinds to just
    # before it and replays it so the next sample recomputes logits at the
    # boundary position instead of reusing the logits from the end of the block.
    block_start = sum(call[1] for call in calls[:speculative_index] if call[0] == "sync") + sum(
        1 for call in calls[:speculative_index] if call[0] == "eval"
    )
    assert ("rewind", block_start + 1) in calls
    rewind_index = next(i for i, call in enumerate(calls) if call == ("rewind", block_start + 1))
    assert ("eval", tokens[2]) in calls[rewind_index:]
    assert [call[1] for call in calls if call[0] == "note_output"] == tokens[:-1]
    assert events[-1] == Stopped("stop_token")
    assert hook.predicates == [True, False, False, True, True, True]
    assert hook.calls == 4


def test_cooperative_predicate_failure_cleans_up_and_keeps_worker_usable() -> None:
    class RaisingHook(CooperativeThinkHook):
        def __init__(self) -> None:
            super().__init__()
            self.armed = False
            self.raised = False

        @override
        def requires_plain_decode(self, *, in_think: bool) -> bool:
            if not in_think:
                self.armed = True
                return False
            if self.armed and not self.raised:
                self.raised = True
                raise RuntimeError("predicate failed")
            return True

    tokens = [*tokenize_rendered("</think>a<think>b"), FAKE_EOS]
    host_samples = iter([tokens[0], tokens[1], tokens[-2], FAKE_EOS])

    def script(prompt: Any, generated: Any) -> int:
        return next(host_samples)

    native = native_for(script=script, speculative=lambda *args: list(tokens[1:-1]))
    native._info = replace(native._info, family="qwen", is_qwen4=True)
    engine = ds4py.open("f.gguf", native=native, mtp=True, ctx=1000)
    try:
        session = engine.session()
        session.append_user("hi")
        session.add_logits_hook(RaisingHook())
        # A predicate error inside a committed block rewinds the block, discards
        # the overlay, and re-raises the original error instead of poisoning the
        # worker.
        with pytest.raises(RuntimeError, match="predicate failed"):
            list(session.run_round(max_tokens=10))
        # The worker stays usable: a later round completes instead of reporting
        # a poisoned worker.
        assert list(session.run_round())[-1] == Stopped("stop_token")
    finally:
        engine.close()


def test_cooperative_predicate_returning_none_stays_plain() -> None:
    class NoneReturningHook:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, view: Any) -> None:
            self.calls += 1

        def requires_plain_decode(self, *, in_think: bool) -> Any:
            return None

    _, calls = run(
        native_for(),
        mtp=True,
        max_tokens=2,
        hooks=(NoneReturningHook(),),
        chat=True,
        think=ThinkMode.NONE,
    )
    assert not any(call[0] == "eval_speculative" for call in calls)


def test_cooperative_predicate_returning_none_inside_block_rewinds() -> None:
    class NoneInsideThinkHook:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, view: Any) -> None:
            self.calls += 1

        def requires_plain_decode(self, *, in_think: bool) -> Any:
            return None if in_think else False

    tokens = [*tokenize_rendered("</think>a<think>b"), FAKE_EOS]
    host_samples = iter([tokens[0], tokens[1], tokens[-2], FAKE_EOS])

    def script(prompt: Any, generated: Any) -> int:
        return next(host_samples)

    native = native_for(script=script, speculative=lambda *args: list(tokens[1:-1]))
    native._info = replace(native._info, family="qwen", is_qwen4=True)
    hook = NoneInsideThinkHook()
    with ds4py.open("f.gguf", native=native, mtp=True, ctx=1000) as engine:
        session = engine.session()
        session.append_user("hi")
        session.add_logits_hook(hook)
        events = list(session.run_round(max_tokens=10))
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()

    assert [event.id for event in events if isinstance(event, Token)] == tokens[:-1]
    # The None return still fails closed: the think opener is rewound to and
    # replayed, so native blocks never advance inside the region.
    assert ("eval", tokens[2]) in calls
    assert [call[1] for call in calls if call[0] == "note_output"] == tokens[:-1]
    assert events[-1] == Stopped("stop_token")


def test_cooperative_boundary_on_last_block_token_defers_rewind() -> None:
    tokens = [*tokenize_rendered("</think>a<think>b"), FAKE_EOS]
    host_samples = iter([tokens[0], tokens[1], tokens[-2], FAKE_EOS])

    def script(prompt: Any, generated: Any) -> int:
        return next(host_samples)

    native = native_for(script=script, speculative=lambda *args: list(tokens[1:3]))
    native._info = replace(native._info, family="qwen", is_qwen4=True)
    hook = CooperativeThinkHook()
    with ds4py.open("f.gguf", native=native, mtp=True, ctx=1000) as engine:
        session = engine.session()
        session.append_user("hi")
        session.add_logits_hook(hook)
        events = list(session.run_round(max_tokens=10))
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()

    assert [event.id for event in events if isinstance(event, Token)] == tokens[:-1]
    # The opener is the final block token, so the block publishes whole and the
    # next sample enters the plain path without an unnecessary rewind.
    assert not any(call[0] == "rewind" for call in calls)
    assert [call[1] for call in calls if call[0] == "note_output"] == tokens[:-1]
    assert events[-1] == Stopped("stop_token")


def test_cooperative_boundary_on_first_block_token_replays() -> None:
    tokens = [*tokenize_rendered("</think><think>a"), FAKE_EOS]
    host_samples = iter([tokens[0], tokens[1], tokens[2], FAKE_EOS])

    def script(prompt: Any, generated: Any) -> int:
        return next(host_samples)

    native = native_for(script=script, speculative=lambda *args: list(tokens[1:-1]))
    native._info = replace(native._info, family="qwen", is_qwen4=True)
    hook = CooperativeThinkHook()
    with ds4py.open("f.gguf", native=native, mtp=True, ctx=1000) as engine:
        session = engine.session()
        session.append_user("hi")
        session.add_logits_hook(hook)
        events = list(session.run_round(max_tokens=10))
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()

    assert [event.id for event in events if isinstance(event, Token)] == tokens[:-1]
    speculative_index = next(i for i, call in enumerate(calls) if call[0] == "eval_speculative")
    block_start = sum(call[1] for call in calls[:speculative_index] if call[0] == "sync") + sum(
        1 for call in calls[:speculative_index] if call[0] == "eval"
    )
    # The opener is the first block token, so the step rewinds to the block
    # start and replays that token to recompute logits at the boundary position.
    assert ("rewind", block_start) in calls
    assert ("eval", tokens[1]) in calls
    assert [call[1] for call in calls if call[0] == "note_output"] == tokens[:-1]
    assert events[-1] == Stopped("stop_token")


def test_speculative_step_honors_remaining_budget() -> None:
    budgets = []

    def speculative(first: int, budget: int, *args: Any) -> list[int]:
        budgets.append(budget)
        return [first, first + 1]

    events, calls = run(native_for(speculative=speculative), mtp=True, max_tokens=2)
    assert events[-1] == Stopped("max_tokens")
    assert budgets == [2]
    assert [call for call in calls if call[0] == "eval_speculative"] == [("eval_speculative", 112, 2, (112, 113))]


def _run_blocks(
    *,
    speculative: bool,
    tool: bool,
    text: str | None = None,
    stop_sequences: tuple[bytes, ...] = (),
    max_tokens: int = 100,
    native_rng: bool = True,
    family: str = "qwen",
) -> tuple[Any, ...]:
    if text is None:
        text = (
            '[TOOL_CALLS]read[ARGS]{"path":"/tmp/x"}'
            if tool and family == "mistral5"
            else "<tool_call><function=read><parameter=path>/tmp/x</parameter></function></tool_call>"
            if tool
            else "a"
        )
    sequence = [*tokenize_rendered(text), FAKE_EOS]
    blocks = [sequence[index : index + 3] for index in range(0, len(sequence), 3)]

    def script(prompt: Any, generated: Any) -> int:
        return sequence[len(generated)] if len(generated) < len(sequence) else FAKE_EOS

    def eval_speculative(first: int, budget: int, eos: int, sampling: Any, rng: Any) -> list[int]:
        assert blocks and first == blocks[0][0]
        block = blocks.pop(0)
        if native_rng:
            for _ in block[1:]:
                mask = (1 << 64) - 1
                value = (rng.value + 0x9E3779B97F4A7C15) & mask
                value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
                value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
                rng.value = value ^ (value >> 31)
        return block

    native = native_for(script=script, speculative=eval_speculative)
    if family == "mistral5":
        native._info = replace(
            native._info,
            family="mistral5",
            is_mistral5=True,
            model_id=8,
            mistral5_model_id="mistral-5-nano",
        )
    elif tool:
        native._info = replace(native._info, family="qwen", is_qwen4=True)
    worker = EngineWorker(native, EngineConfig(Path("f"), ctx=100, mtp=speculative))
    transcript = Transcript()
    transcript.append([5, 6], "user")
    list(worker.submit(SyncJob((5, 6))))
    stream = RoundStream(worker.info, ThinkMode.NONE) if tool else None
    rng = Rng(1)
    job = GenerateJob(
        SamplingPolicy(temperature=0.0),
        rng,
        max_tokens,
        transcript,
        think_mode=ThinkMode.NONE if tool else None,
        stream=stream,
        control=stream.control if stream is not None else ControlSpan(stop_sequences),
        decode_step=SpeculativeStep() if speculative else PlainStep(),
    )
    events = list(worker.submit(job))
    position = worker.call(lambda e, s: s.pos()).result()
    sampled = list(stream.sampled_tokens if stream is not None else job.sampled_tokens)
    info = worker.info
    worker.close()
    return events, transcript.tokens, stream, position, rng.state.value, sampled, info


@pytest.mark.parametrize("family", ["qwen", "mistral5"])
def test_speculative_step_matches_plain_at_stop_and_tool_boundaries(family: str) -> None:
    for tool in (False, True):
        speculative = _run_blocks(speculative=True, tool=tool, family=family)
        plain = _run_blocks(speculative=False, tool=tool, family=family)
        assert speculative[:2] == plain[:2]
        if tool:
            assert speculative[0][-1] == Stopped("tool_call_complete")
            assert speculative[2].snapshot == plain[2].snapshot
        assert speculative[3] == plain[3]
        assert speculative[4:] == plain[4:]


def test_complete_speculative_block_matches_serial_rng_consumption() -> None:
    speculative = _run_blocks(speculative=True, tool=False, text="abc", max_tokens=3, native_rng=True)
    plain = _run_blocks(speculative=False, tool=False, text="abc", max_tokens=3)
    assert speculative[:2] == plain[:2]
    assert speculative[3] == plain[3]
    assert speculative[4] == plain[4] == 12793040940332582595


def test_speculative_step_remaining_one_never_passes_zero_budget() -> None:
    budgets = []

    def speculative(first: int, budget: int, *args: Any) -> list[int]:
        budgets.append(budget)
        return [first]

    events, calls = run(native_for(speculative=speculative), mtp=True, max_tokens=1)
    assert events[-1] == Stopped("max_tokens")
    assert budgets == [1]
    assert len([call for call in calls if call[0] == "note_output"]) == 1


def test_stop_first_token_never_calls_speculative_eval() -> None:
    def speculative(*args: Any) -> list[int]:
        raise AssertionError("stop token entered speculative eval")

    events, calls = run(
        native_for(speculative=speculative, script=lambda prompt, generated: FAKE_EOS),
        mtp=True,
    )
    assert events[-1] == Stopped("stop_token")
    assert not any(call[0] == "eval_speculative" for call in calls)


def test_seventeen_token_block_stays_within_native_capacity() -> None:
    def speculative(first: int, budget: int, *args: Any) -> list[int]:
        assert budget == 17
        return list(range(first, first + 17))

    events, calls = run(native_for(speculative=speculative), mtp=True, max_tokens=17)
    assert events[-1] == Stopped("max_tokens")
    assert len([call for call in calls if call[0] == "note_output"]) == 17
    assert not any(call[0] == "rewind" for call in calls)


def test_native_speculative_error_publishes_no_uncertain_tokens() -> None:
    def speculative(*args: Any) -> list[int]:
        raise EngineError("native speculative failure")

    with ds4py.open("f.gguf", native=native_for(speculative=speculative), mtp=True) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        with pytest.raises(EngineError, match="native speculative failure"):
            list(session.run_round())
        assert session.transcript.tokens == (5, 6)
        with pytest.raises(WorkerPoisonedError):
            list(session.run_round())


@pytest.mark.parametrize(
    ("family", "text"),
    [
        ("qwen", "<tool_call><wrong>"),
        ("mistral5", '[TOOL_CALLS]read[ARGS]{"path":'),
    ],
)
def test_speculative_step_matches_plain_at_malformed_parser_input(family: str, text: str) -> None:
    speculative = _run_blocks(speculative=True, tool=True, text=text, family=family)
    plain = _run_blocks(speculative=False, tool=True, text=text, family=family)
    assert speculative[:2] == plain[:2]
    assert speculative[0][-1] == Stopped("parser_error")
    assert speculative[2].snapshot == plain[2].snapshot
    assert speculative[3:] == plain[3:]


def test_speculative_step_matches_plain_at_stop_sequences() -> None:
    speculative = _run_blocks(speculative=True, tool=False, text="aSTOP", stop_sequences=(b"STOP",))
    plain = _run_blocks(speculative=False, tool=False, text="aSTOP", stop_sequences=(b"STOP",))
    assert speculative[:2] == plain[:2]
    assert speculative[3] == plain[3]
    # A native block can consume EOS beyond the stop string before the host
    # truncates publication, so only the published token stream must match.
    assert speculative[5] == plain[5]


def test_cancellation_publishes_only_the_completed_native_block() -> None:
    cancelled = threading.Event()
    calls = 0

    def speculative(first: int, *args: Any) -> list[int]:
        nonlocal calls
        calls += 1
        cancelled.set()
        return [first, first + 1]

    with ds4py.open("f.gguf", native=native_for(speculative=speculative), mtp=True, cancel=cancelled) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        events = list(session.run_round(max_tokens=10))
        native_calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
    assert events[-1] == Stopped("interrupted")
    assert calls == 1
    assert len([call for call in native_calls if call[0] == "note_output"]) == 2


def test_speculative_context_reserve_rewinds_the_suffix() -> None:
    def speculative(first: int, *args: Any) -> list[int]:
        return list(range(first, first + 10))

    events, calls = run(native_for(speculative=speculative), mtp=True, max_tokens=10, ctx=10)
    assert events[-1] == Stopped("context_reserve")
    assert ("rewind", 9) in calls
    assert len([call for call in calls if call[0] == "note_output"]) == 7


def test_speculative_reserve_resume_does_not_reset_presence() -> None:
    native = native_for(speculative=lambda first, *args: [first, first + 1])
    with ds4py.open("f.gguf", ctx=673, think=ThinkMode.NONE, native=native, mtp=True) as engine:
        engine.configure_sampling(presence_penalty=1.5)
        session = engine.session()
        session.append_user("hi")
        events = session.run_round()
        initial = []
        for event in events:
            initial.append(event)
            if isinstance(event, ReserveReached):
                pause = event
                break
        else:
            raise AssertionError("speculative round did not pause")
        session._worker.call(lambda e, s: setattr(s, "_ctx", 1024)).result()
        pause.resume(0)
        completed = [*initial, *list(events)]
        assert completed[-1] == Stopped("stop_token")
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
        assert calls.count(("begin_sampling", 1.5)) == 1
        retained = [event.id for event in completed if isinstance(event, Token)]
        assert [call for call in calls if call[0] == "note_output"] == [("note_output", token) for token in retained]


def test_payload_round_trip_after_speculative_rewind() -> None:
    def speculative(first: int, *args: Any) -> list[int]:
        return [first, FAKE_EOS, first + 1]

    with ds4py.open("f.gguf", native=native_for(speculative=speculative), mtp=True) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        assert list(session.run_round())[-1] == Stopped("stop_token")
        assert session.transcript.tokens == (5, 6, 112)
        saved = io.BytesIO()
        session.save_payload(saved, header=b"test")
        payload = saved.getvalue()
        assert payload[:4] == b"test"
        loaded = session.load_payload(io.BytesIO(payload[4:]), payload_bytes=len(payload) - 4)
        assert loaded == [5, 6, 112]
        assert session._worker.call(lambda e, s: s.tokens()).result() == loaded


class RestartSession:
    def __init__(
        self,
        first: int,
        marker: int,
        following: int,
        *,
        suffix: list[int] | None = None,
        invalidate_on_rewind: bool = False,
        greedy_exit: bool = False,
    ) -> None:
        self.native_tokens = [5, 6]
        self.valid = True
        self.invalidate_on_rewind = invalidate_on_rewind
        self.greedy_exit = greedy_exit
        self.suffix = list(suffix) if suffix is not None else [following]
        self.sample_tokens = [first, marker, *self.suffix]
        self.marker = marker
        self.following = following
        self.calls: list[tuple[Any, ...]] = []
        self.rng = 0
        self.sample_calls: list[tuple[Any, ...]] = []
        self.transcript: Transcript | None = None

    def pos(self) -> int:
        return len(self.native_tokens)

    def ctx(self) -> int:
        return 100

    def sample(self, *args: Any) -> int:
        self.sample_calls.append(args)
        index = len(self.native_tokens) - 2
        return self.sample_tokens[index] if index < len(self.sample_tokens) else FAKE_EOS

    def eval(self, token: int) -> None:
        if not self.valid:
            raise EngineError("decode requires a synchronized checkpoint")
        self.native_tokens.append(token)
        self.calls.append(("eval", token))

    def eval_speculative(self, first: int, *args: Any) -> list[int]:
        block = [first]
        # The first native block contains a boundary marker and a later token.
        if not any(call[0] == "eval_speculative" for call in self.calls):
            block = [first, self.marker, self.following]
        elif self.greedy_exit and len([call for call in self.calls if call[0] == "eval_speculative"]) == 1:
            block = [first, *self.suffix[1:]]
        self.native_tokens.extend(block)
        self.calls.append(("eval_speculative", first, tuple(block)))
        return block

    def rewind(self, position: int) -> None:
        del self.native_tokens[position:]
        self.valid = not self.invalidate_on_rewind
        self.calls.append(("rewind", position))

    def tokens(self) -> list[int]:
        return list(self.native_tokens)

    def common_prefix(self, tokens: Any) -> int:
        return len(self.native_tokens) if self.valid else 0

    def sync(self, tokens: Any, **kwargs: Any) -> Any:
        self.valid = True
        self.calls.append(("sync", len(tokens)))
        return SyncStatus.DONE

    def checkpoint_valid(self) -> bool:
        return self.valid

    def begin_sampling(self, presence_penalty: float) -> None:
        pass

    def note_output(self, token: int) -> None:
        self.calls.append(("note_output", token))


def exercise_restart(
    session: RestartSession,
    poisoned: list[BaseException] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[str, Transcript, list[Any]]:
    native = native_for()
    native._info = replace(native._info, family="qwen", is_qwen4=True, mtp_exact_sampling=True)
    engine = native.open_engine(EngineConfig(Path("f"), mtp=True))
    transcript = Transcript()
    session.transcript = transcript
    transcript.append([5, 6], "user")
    stream = RoundStream(engine.info(), ThinkMode.NONE)
    events = []
    reason = generate(
        engine,
        cast("SessionHandle", session),
        GenerateJob(
            SamplingPolicy(temperature=0.6),
            Rng(1),
            100,
            transcript,
            think_mode=ThinkMode.NONE,
            stream=stream,
            control=stream.control,
            decode_step=SpeculativeStep(),
        ),
        cancelled=(lambda: False) if cancelled is None else cancelled,
        emit=events.append,
        step=SpeculativeStep(),
        poison=None if poisoned is None else poisoned.append,
    )
    return reason, transcript, events


@pytest.mark.parametrize("invalidate_on_rewind", [False, True])
def test_exact_sampling_restarts_at_a_reachable_greedy_boundary(invalidate_on_rewind: bool) -> None:
    native = native_for()
    native._info = replace(native._info, family="qwen", is_qwen4=True, mtp_exact_sampling=True)
    engine = native.open_engine(EngineConfig(Path("f"), mtp=True))
    first = tokenize_rendered("a")[0]
    call = tokenize_rendered("<tool_call><function=read><parameter=path>x</parameter></function></tool_call>")
    marker = call[0]
    suffix = call[1:]
    following = suffix[0]
    session = RestartSession(
        first,
        marker,
        following,
        suffix=suffix,
        invalidate_on_rewind=invalidate_on_rewind,
    )
    transcript = Transcript()
    transcript.append([5, 6], "user")
    stream = RoundStream(engine.info(), ThinkMode.NONE)
    reason = generate(
        engine,
        cast("SessionHandle", session),
        GenerateJob(
            SamplingPolicy(temperature=0.6),
            Rng(1),
            100,
            transcript,
            think_mode=ThinkMode.NONE,
            stream=stream,
            control=stream.control,
            decode_step=SpeculativeStep(),
        ),
        cancelled=lambda: False,
        emit=lambda event: None,
        step=SpeculativeStep(),
    )
    block_start = 2
    assert reason == "tool_call_complete", (session.calls, transcript.tokens, stream.snapshot)
    assert ("rewind", block_start + 1) in session.calls
    assert ("eval", marker) in session.calls
    assert transcript.tokens == (5, 6, first, marker, *suffix)
    assert [call for call in session.calls if call[0] == "note_output"] == [
        ("note_output", token) for token in (first, marker, *suffix)
    ]
    assert session.sample_calls[1][:4] == (0.0, 0, 1.0, 0.0)
    if invalidate_on_rewind:
        sync_index = session.calls.index(("sync", 3))
        eval_index = session.calls.index(("eval", marker))
        assert sync_index < eval_index


def test_exact_sampling_restarts_when_a_post_restart_block_leaves_greedy() -> None:
    session = make_restart_session(RestartSession, greedy_exit=True)
    reason, transcript, events = exercise_restart(session)
    assert reason == "tool_call_complete", (session.calls, transcript.tokens, events)
    first = tokenize_rendered("a")[0]
    call = tokenize_rendered("<tool_call><function=read><parameter=path>x</parameter></function></tool_call>")
    assert transcript.tokens == (5, 6, first, *call)
    rewinds = [call for call in session.calls if call[0] == "rewind"]
    assert len(rewinds) == 2


class CancelledReplaySession(RestartSession):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.cancel_event = threading.Event()

    @override
    def sync(self, tokens: Any, **kwargs: Any) -> Any:
        self.calls.append(("sync", len(tokens)))
        self.cancel_event.set()
        return SyncStatus.INTERRUPTED


def test_cancelled_restart_replay_is_recoverable_and_not_poisoned() -> None:
    session = make_restart_session(CancelledReplaySession, invalidate_on_rewind=True)
    poisoned: list[BaseException] = []
    reason, transcript, _ = exercise_restart(session, poisoned, session.cancel_event.is_set)
    assert reason == "interrupted"
    assert transcript.tokens == (5, 6)
    assert session.pos() == 2
    assert poisoned == []


def make_restart_session[T: RestartSession](cls: type[T], **kwargs: Any) -> T:
    first = tokenize_rendered("a")[0]
    call = tokenize_rendered("<tool_call><function=read><parameter=path>x</parameter></function></tool_call>")
    suffix = call[1:]
    return cls(first, call[0], suffix[0], suffix=suffix, **kwargs)


class RewindFailureSession(RestartSession):
    @override
    def rewind(self, position: int) -> None:
        self.calls.append(("rewind", position))
        raise EngineError("rewind failed")


class InterruptedReplaySession(RestartSession):
    @override
    def sync(self, tokens: Any, **kwargs: Any) -> Any:
        self.calls.append(("sync", len(tokens)))
        return SyncStatus.INTERRUPTED


class RestartEvalFailureSession(RestartSession):
    @override
    def eval(self, token: int) -> None:
        self.calls.append(("eval", token))
        raise EngineError("restart eval failed")


@pytest.mark.parametrize(
    ("cls", "message"),
    [
        (RewindFailureSession, "rewind failed"),
        (InterruptedReplaySession, "restart was interrupted"),
        (RestartEvalFailureSession, "restart eval failed"),
    ],
)
def test_speculative_restart_failures_publish_no_uncertain_state(cls: type[RestartSession], message: str) -> None:
    session = make_restart_session(cls, invalidate_on_rewind=True)
    poisoned: list[BaseException] = []
    with pytest.raises(EngineError, match=message):
        exercise_restart(session, poisoned)
    assert len(poisoned) == 1
    assert message in str(poisoned[0])
    assert session.transcript is not None
    assert session.transcript.tokens == (5, 6)
    assert not any(call[0] == "note_output" for call in session.calls)


def test_empty_speculative_block_is_a_decode_error() -> None:
    with pytest.raises(EngineError, match="decode returned no tokens"):
        run(native_for(speculative=lambda *args: []), mtp=True)


@pytest.mark.parametrize("max_tokens", [1, 2])
def test_empty_speculative_block_after_cancellation_is_interrupted(max_tokens: int) -> None:
    cancelled = threading.Event()

    def speculative(*args: Any) -> list[int]:
        cancelled.set()
        return []

    with ds4py.open("f.gguf", native=native_for(speculative=speculative), mtp=True, cancel=cancelled) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        events = list(session.run_round(max_tokens=max_tokens))
    assert events[-1] == Stopped("interrupted")


# --- Mistral embedded MTP parity -------------------------------------------------


def test_mistral_family_identity_applies_without_tools() -> None:
    *_, info = _run_blocks(speculative=True, tool=False, family="mistral5", max_tokens=1)
    assert info.family == "mistral5"
    assert info.is_mistral5 is True


def test_mistral_speculative_step_returns_multi_token_blocks() -> None:
    def speculative(first: int, *args: Any) -> list[int]:
        return [first, first + 1, first + 2]

    events, calls = run(mistral_native_for(speculative=speculative), mtp=True, max_tokens=3)
    assert events[-1] == Stopped("max_tokens")
    blocks = [call for call in calls if call[0] == "eval_speculative"]
    assert blocks == [("eval_speculative", 112, 3, (112, 113, 114))]
    assert all(len(block[3]) > 1 for block in blocks)
    assert [call for call in calls if call[0] == "note_output"] == [("note_output", token) for token in (112, 113, 114)]


def test_mistral_speculative_matches_serial_multi_token_rng() -> None:
    speculative = _run_blocks(
        speculative=True, tool=False, text="abc", max_tokens=3, native_rng=True, family="mistral5"
    )
    plain = _run_blocks(speculative=False, tool=False, text="abc", max_tokens=3, native_rng=True, family="mistral5")
    assert speculative[:2] == plain[:2]
    assert speculative[3] == plain[3]
    assert speculative[4] == plain[4] == 12793040940332582595


def test_mistral_speculative_context_reserve_rewinds_the_suffix() -> None:
    def speculative(first: int, *args: Any) -> list[int]:
        return list(range(first, first + 10))

    events, calls = run(mistral_native_for(speculative=speculative), mtp=True, max_tokens=10, ctx=10)
    assert events[-1] == Stopped("context_reserve")
    assert ("rewind", 9) in calls
    assert len([call for call in calls if call[0] == "note_output"]) == 7


def test_mistral_speculative_reserve_resume_does_not_reset_presence() -> None:
    native = mistral_native_for(speculative=lambda first, *args: [first, first + 1])
    with ds4py.open("f.gguf", ctx=12, think=ThinkMode.NONE, native=native, mtp=True) as engine:
        engine.configure_sampling(presence_penalty=1.5)
        session = engine.session()
        session.append_user("hi")
        events = session.run_round()
        initial = []
        for event in events:
            initial.append(event)
            if isinstance(event, ReserveReached):
                pause = event
                break
        else:
            raise AssertionError("speculative round did not pause")
        session._worker.call(lambda e, s: setattr(s, "_ctx", 1024)).result()
        pause.resume(0)
        completed = [*initial, *list(events)]
        assert completed[-1] == Stopped("stop_token")
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
        assert calls.count(("begin_sampling", 1.5)) == 1
        retained = [event.id for event in completed if isinstance(event, Token)]
        assert [call for call in calls if call[0] == "note_output"] == [("note_output", token) for token in retained]


def test_mistral_payload_round_trip_after_speculative_rewind() -> None:
    def speculative(first: int, *args: Any) -> list[int]:
        return [first, FAKE_EOS, first + 1]

    with ds4py.open("f.gguf", native=mistral_native_for(speculative=speculative), mtp=True) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        assert list(session.run_round())[-1] == Stopped("stop_token")
        assert session.transcript.tokens == (5, 6, 112)
        saved = io.BytesIO()
        session.save_payload(saved, header=b"test")
        payload = saved.getvalue()
        assert payload[:4] == b"test"
        loaded = session.load_payload(io.BytesIO(payload[4:]), payload_bytes=len(payload) - 4)
        assert loaded == [5, 6, 112]
        assert session._worker.call(lambda e, s: s.tokens()).result() == loaded


def test_mistral_cancellation_publishes_only_the_completed_native_block() -> None:
    cancelled = threading.Event()
    calls = 0

    def speculative(first: int, *args: Any) -> list[int]:
        nonlocal calls
        calls += 1
        cancelled.set()
        return [first, first + 1]

    with ds4py.open("f.gguf", native=mistral_native_for(speculative=speculative), mtp=True, cancel=cancelled) as engine:
        session = engine.session()
        session.append_tokens([5, 6], "user")
        events = list(session.run_round(max_tokens=10))
        native_calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
    assert events[-1] == Stopped("interrupted")
    assert calls == 1
    assert len([call for call in native_calls if call[0] == "note_output"]) == 2
