"""Exact projection must follow preparation without consuming any live state."""

from collections.abc import Sequence
from copy import deepcopy
from typing import Any, cast, override

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from test_binding import fake_engine, tool, user

from ds4py import binding as binding_module
from ds4py._native.fake import FakeSession, FakeSnapshot
from ds4py._native.protocol import CancelFn, ProgressFn, SyncStatus
from ds4py.binding import MessageBinder
from ds4py.binding_plan import BindingConfig, BindingState, plan_transition
from ds4py.capabilities.system_notes import DS4SystemNotes
from ds4py.engine.lifecycle import SessionEvent
from ds4py.engine.prompt import PromptBuilder
from ds4py.engine.session import Session
from ds4py.engine.transcript import TranscriptReplacement
from ds4py.engine.worker import SyncJob
from ds4py.errors import EngineError
from ds4py.message_rendering import MessageRenderer
from ds4py.store import SegmentProvenance


def snapshot(binder: MessageBinder, messages: list[ModelMessage]) -> object:
    session = binder.session

    def native_snapshot(engine: object, native: object) -> object:
        assert isinstance(native, FakeSession)
        return native.tokens(), list(native.calls)

    native = session._worker.call(native_snapshot).result()
    notes = binder.note_provider
    return deepcopy(
        (
            messages,
            binder.records(),
            binder._bound_messages,
            binder._signature,
            binder._restored,
            binder._restored_notes,
            None
            if notes is None
            else (notes.hints_enabled, notes._date_emitted, notes._hints_full_emitted, notes._hints_applied),
            session.transcript.chat,
            session.transcript.tokens,
            [(s.start, s.end, s.kind, dict(s.meta)) for s in session.transcript.segments],
            native,
        )
    )


def assert_projection(binder: MessageBinder, messages: list[ModelMessage], expected: int, *, bound: bool) -> None:
    before = snapshot(binder, messages)
    counts = [binder.project_request(messages, bound=bound) for _ in range(2)]
    assert snapshot(binder, messages) == before
    binder.prepare(messages)
    actual = len(binder.session.transcript) + len(
        PromptBuilder(binder.session.engine).assistant_prefix(binder.session.transcript.tokens)
    )
    assert actual == expected
    assert counts == [expected, expected]


def test_plan_transition_from_explicit_state_matches_preparation() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.note_provider = DS4SystemNotes(session, hints=True, clock=lambda: "fixed")
        messages = [user("request")]
        # The snapshot comes from the real session, not from a second binder.
        state = BindingState(
            records=(),
            bound_messages=(),
            signature=None,
            restored=False,
            restored_notes={},
            session=session,
            renderer=MessageRenderer(engine),
        )
        plan = plan_transition(
            state,
            binder.prepare_messages(messages),
            BindingConfig((), None, None),
            binder.note_provider,
            system_changed=True,
        )
        projected = binder.project_request(messages)
        binder.prepare(messages)
        expected = len(session.transcript) + len(PromptBuilder(engine).assistant_prefix(session.transcript.tokens))
        assert plan.projected_tokens == projected == expected

        # The populated incremental path plans the same append as preparation.
        messages.append(user("next"))
        incremental = plan_transition(
            binder._binding_state(),
            binder.prepare_messages(messages),
            BindingConfig((), None, binder._signature),
            binder.note_provider,
            system_changed=False,
        )
        bound = binder.project_request(messages, bound=True)
        binder.prepare(messages)
        expected = len(session.transcript) + len(PromptBuilder(engine).assistant_prefix(session.transcript.tokens))
        assert incremental.change.kind == "append"
        assert incremental.projected_tokens == bound == expected


def test_pending_note_rewrites_unchanged_bound_request() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        notes = DS4SystemNotes(session, hints=True, clock=lambda: "fixed")
        binder.note_provider = notes
        messages: list[ModelMessage] = [user("go")]
        binder.prepare(messages)
        notes.hints_enabled = False
        # Historical projection: 1435; preparation: 1528.
        assert_projection(binder, messages, 1528, bound=True)


def test_fresh_configured_notes_match_prepare() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        binder.note_provider = DS4SystemNotes(session, hints=True, clock=lambda: "fixed")
        # Historical projection: 676; preparation: 1440.
        assert_projection(binder, [user("request")], 1440, bound=False)


def test_preview_consumes_hints_once_across_suffix_requests() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        notes = DS4SystemNotes(session, clock=lambda: "fixed")
        binder.note_provider = notes
        messages: list[ModelMessage] = [user("go")]
        binder.prepare(messages)
        notes.hints_enabled = True
        messages.extend([user("one"), user("two")])
        # Historical projection: 2113; preparation: 1443.
        assert_projection(binder, messages, 1443, bound=True)


def test_clock_failure_leaves_binding_messages_and_provider_untouched() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)

        def fail_clock() -> str:
            raise ValueError("clock failed")

        binder.note_provider = DS4SystemNotes(session, clock=fail_clock)
        messages: list[ModelMessage] = [user("go")]
        before = snapshot(binder, messages)
        with pytest.raises(ValueError, match="clock failed"):
            binder.prepare(messages)
        assert snapshot(binder, messages) == before


class _FailingPublication(DS4SystemNotes):
    """Fail the publication that installs one already dated note checkpoint."""

    def __init__(self, session: Session, *, at: int) -> None:
        super().__init__(session, hints=True, clock=lambda: "fixed")
        self.seen = 0
        self._at = at

    @override
    def apply_preview(self, state: Any) -> None:
        if state.date_emitted:
            self.seen += 1
            if self.seen == self._at:
                raise EngineError("append failed")
        super().apply_preview(state)


@pytest.mark.parametrize("fail_at", [1, 2])
def test_partial_append_rolls_back_to_last_completed_message(fail_at: int) -> None:
    # Appends publish whole groups: a rejected group leaves no partial tokens.
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        notes = _FailingPublication(session, at=fail_at)
        binder.note_provider = notes
        messages: list[ModelMessage] = [user("one"), user("two")]
        session.start_chat()
        preamble = session.transcript.tokens
        with pytest.raises(EngineError, match="append failed"):
            binder.prepare(messages)
        if fail_at == 1:
            assert session.transcript.tokens == preamble
            assert binder.records() == ()
            assert not notes._date_emitted
            assert not notes._hints_full_emitted
            assert all(message.metadata is None for message in messages)
        else:
            assert len(binder.records()) == 1
            assert len(session.transcript) == binder.records()[0].end
            assert [s.meta.get("subtype") for s in session.transcript.segments if s.kind == "note"] == [
                "date",
                "hints_full",
            ]
            assert notes._date_emitted and notes._hints_full_emitted
            assert messages[0].metadata is not None
            assert messages[1].metadata is None
        binder.prepare(messages)
        assert len(binder.records()) == 2
        assert [s.meta.get("subtype") for s in session.transcript.segments if s.kind == "note"] == [
            "date",
            "hints_full",
        ]


def test_binding_key_publication_copies_each_committed_message_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only publication copies planned metadata onto request targets: the old
    # whole-prefix publish copied 1+2+...+N keys (10 -> 55, 20 -> 210).
    copies: list[str] = []
    real = binding_module.deepcopy

    def counting(value: object) -> object:
        if isinstance(value, dict) and "ds4.key" in value:
            copies.append("ds4.key")
        return real(value)

    monkeypatch.setattr(binding_module, "deepcopy", counting)
    for count in (10, 20):
        copies.clear()
        with fake_engine() as engine:
            binder = MessageBinder(engine.session())
            messages: list[ModelMessage] = [user(f"message {index}") for index in range(count)]
            binder.prepare(messages)
            assert len(copies) == count
            binder.prepare(messages)
            assert len(copies) == count


def test_published_metadata_is_not_aliased_to_bound_copies() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        messages: list[ModelMessage] = [user("one"), user("two")]
        binder.prepare(messages)
        published = messages[0].metadata
        assert published is not None
        assert binder._bound_messages[0].metadata is not published
        assert binder._bound_messages[0].metadata == published
        published["ds4.key"] = "changed"
        assert binder._bound_messages[0].metadata is not None
        assert binder._bound_messages[0].metadata["ds4.key"] != "changed"


def test_unchanged_processed_prefix_recovers_missing_keys_once() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        messages: list[ModelMessage] = [user("one"), user("two")]
        binder.prepare(messages)
        keys = [cast("Any", message.metadata)["ds4.key"] for message in messages]
        processed: list[ModelMessage] = [ModelRequest([UserPromptPart("one")]), ModelRequest([UserPromptPart("two")])]
        change = binder.prepare(processed)
        assert change.kind == "unchanged"
        assert [cast("Any", message.metadata)["ds4.key"] for message in processed] == keys


def test_plan_transition_reconciles_separate_requests_with_bound_merge() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        merged = ModelRequest([UserPromptPart("one"), UserPromptPart("two")])
        binder.prepare([merged])
        bound_key = binder.records()[0].key
        separate = [ModelRequest([UserPromptPart("one")]), ModelRequest([UserPromptPart("two")])]

        plan = plan_transition(
            binder._binding_state(),
            binder.prepare_messages(separate),
            BindingConfig((), None, binder._signature),
            None,
            system_changed=False,
        )

        assert plan.change.kind == "unchanged"
        assert len(plan.messages) == 1
        assert (plan.messages[0].metadata or {}).get("ds4.key") == bound_key


def test_bound_projection_rejects_before_preprocessing(monkeypatch: pytest.MonkeyPatch) -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())

        def unused(messages: Sequence[ModelMessage]) -> object:
            raise AssertionError("bound projection must guard before preprocessing")

        monkeypatch.setattr(binder, "prepare_messages", unused)
        with pytest.raises(EngineError, match="initialized chat"):
            binder.project_request([user("go")], bound=True)


def test_bound_projection_rejects_supplied_tools() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        with pytest.raises(ValueError, match="bound request accepts no tools or instructions"):
            binder.project_request([user("go")], tools=[tool()], bound=True)


def test_bound_projection_rejects_supplied_instructions() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        with pytest.raises(ValueError, match="bound request accepts no tools or instructions"):
            binder.project_request([user("go")], instructions="rules", bound=True)


def test_bound_projection_requires_initialized_chat_but_accepts_zero_records() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        with pytest.raises(EngineError, match="initialized chat"):
            binder.project_request([user("go")], bound=True)
        session.start_chat()
        binder.note_provider = DS4SystemNotes(session, hints=True, clock=lambda: "fixed")
        assert binder.project_request([user("request")], bound=True) == 1440
        session.new()
        binder.forget()
        with pytest.raises(EngineError, match="initialized chat"):
            binder.project_request([user("go")], bound=True)


@pytest.mark.parametrize(
    "transition",
    ["same-key", "unkeyed", "merged", "configuration", "native-restore", "rendered-restore", "compacted", "new"],
)
def test_projection_tracks_binding_transitions_without_live_mutation(transition: str) -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        notes = DS4SystemNotes(session, hints=True, clock=lambda: "fixed")
        binder.note_provider = notes
        messages: list[ModelMessage] = [user("one"), user("two")]
        binder.prepare(messages)
        original_tokens = session.transcript.tokens
        saved = binder.export_segments()
        tools = []
        instructions = None
        if transition == "same-key":
            first = messages[0].parts[0]
            assert isinstance(first, UserPromptPart)
            first.content = "edited"
        elif transition == "unkeyed":
            messages = deepcopy(messages)
            for message in messages:
                message.metadata = None
        elif transition == "merged":
            first, second = messages
            assert isinstance(first, ModelRequest) and isinstance(second, ModelRequest)
            messages = [ModelRequest([*first.parts, *second.parts])]
        elif transition == "configuration":
            tools = [tool()]
            instructions = "new rules"
        elif transition == "native-restore":
            binder = MessageBinder(session)
            binder.note_provider = notes
            binder.restore(messages, saved)
        elif transition == "rendered-restore":
            session.new()
            binder.forget()
            binder.restore_notes(saved)
            notes.restore_from_segments(saved)
        elif transition == "compacted":
            notes._on_compacted(SessionEvent("compacted", session.id, {}))
            notes.hints_enabled = False
        elif transition == "new":
            session.new()
            binder.forget()
            notes.sync_from_segments([])
        messages.extend([user("three"), user("four")])
        before = snapshot(binder, messages)
        counts = [binder.project_request(messages, tools=tools, instructions=instructions) for _ in range(2)]
        assert snapshot(binder, messages) == before
        binder.prepare(messages, tools=tools, instructions=instructions)
        actual = len(session.transcript) + len(PromptBuilder(engine).assistant_prefix(session.transcript.tokens))
        assert counts == [actual, actual]
        subtypes = [s.meta.get("subtype") for s in session.transcript.segments if s.kind == "note"]
        assert subtypes.count("date") == 1
        assert subtypes.count("hints_full") == 1
        assert subtypes.count("hints_off") == (1 if transition == "compacted" else 0)
        if transition in {"native-restore", "rendered-restore", "merged", "unkeyed"}:
            assert session.transcript.tokens[: len(original_tokens)] == original_tokens
        assert binder._restored_notes == {}


def test_native_start_failure_does_not_consume_planned_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        notes = DS4SystemNotes(session, hints=True, clock=lambda: "fixed")
        binder.note_provider = notes
        messages: list[ModelMessage] = [user("go")]

        def fail_sync(self: FakeSession, *args: Any, **kwargs: Any) -> Any:
            raise EngineError("native failed")

        monkeypatch.setattr(FakeSession, "sync", fail_sync)
        with pytest.raises(EngineError, match="native failed"):
            binder.prepare(messages)
        assert not session.transcript.chat
        assert session.transcript.tokens == ()
        assert binder.records() == ()
        assert binder._signature is None
        assert not notes._date_emitted and not notes._hints_full_emitted
        assert messages[0].metadata is None
        monkeypatch.undo()
        binder.prepare(messages)
        assert notes._date_emitted and notes._hints_full_emitted


def test_prepare_renders_note_content_once_without_re_reading_clock() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        calls: list[str] = []

        def clock() -> str:
            calls.append("read")
            assert len(calls) == 1
            return "chosen time"

        notes = DS4SystemNotes(session, clock=clock)
        binder.note_provider = notes
        binder.prepare([user("one"), user("two"), user("three")])
        assert calls == ["read"]
        note_texts = [s.meta.get("text") for s in session.transcript.segments if s.kind == "note"]
        assert note_texts == [
            "Current local date and time at session start: chosen time. Use this only when date or time matters."
        ]


def test_speculative_later_clock_failure_leaves_earlier_hints_unconsumed() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)

        def fail_clock() -> str:
            raise ValueError("later clock failed")

        binder.note_provider = DS4SystemNotes(session, hints=True, clock=fail_clock)
        messages: list[ModelMessage] = [ModelRequest([ToolReturnPart("read", "result")]), user("go")]
        before = snapshot(binder, messages)
        with pytest.raises(ValueError, match="later clock failed"):
            binder.prepare(messages)
        assert snapshot(binder, messages) == before


def test_unchanged_pending_date_renders_clock_once() -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        messages: list[ModelMessage] = [user("go")]
        binder.prepare(messages)
        calls = 0

        def clock() -> str:
            nonlocal calls
            calls += 1
            if calls > 1:
                raise ValueError("clock was read twice")
            return "chosen time"

        notes = DS4SystemNotes(session, clock=clock)
        binder.note_provider = notes
        binder.prepare(messages)
        assert calls == 1
        assert notes._date_emitted
        assert len([s for s in session.transcript.segments if s.kind == "note"]) == 1


@pytest.mark.parametrize("failure", ["sync-after-write", "checkpoint"])
def test_native_preamble_write_failure_reuses_only_system_prefix_on_retry(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        notes = DS4SystemNotes(session, hints=True, clock=lambda: "fixed")
        binder.note_provider = notes
        messages: list[ModelMessage] = [user("go")]
        initial_notes = notes.checkpoint()
        system = tuple(token for segment in PromptBuilder(engine).begin() for token in segment.tokens)
        assert len(system) == 666
        sync = FakeSession.sync

        def write_then_fail(
            self: FakeSession,
            tokens: Sequence[int],
            *,
            progress: ProgressFn | None = None,
            cancel: CancelFn | None = None,
        ) -> SyncStatus:
            sync(self, tokens, progress=progress, cancel=cancel)
            assert tuple(self.tokens()) == system
            raise EngineError("sync failed after write")

        def fail_checkpoint(self: FakeSession) -> FakeSnapshot:
            assert tuple(self.tokens()) == system
            raise EngineError("checkpoint failed")

        if failure == "sync-after-write":
            monkeypatch.setattr(FakeSession, "sync", write_then_fail)
        else:
            monkeypatch.setattr(FakeSession, "save_snapshot", fail_checkpoint)
        with pytest.raises(EngineError, match="failed"):
            binder.prepare(messages)

        def native_tokens(engine: object, native: object) -> tuple[int, ...]:
            assert isinstance(native, FakeSession)
            return tuple(native.tokens())

        # Successfully written native cache is reusable, not a committed chat or
        # speculative notes. Python preparation rolled back its unfinished chat.
        assert session._worker.call(native_tokens).result() == system
        assert not session.transcript.chat
        assert session.transcript.tokens == ()
        assert binder.records() == ()
        assert binder._bound_messages == []
        assert binder._signature is None
        assert session.history.checkpoint_tokens == {}
        assert notes.checkpoint() == initial_notes
        assert messages[0].metadata is None
        monkeypatch.undo()

        binder.prepare(messages)
        assert session.transcript.chat
        assert session._worker.call(native_tokens).result() == system
        assert len(binder.records()) == 1
        record = binder.records()[0]
        assert messages[0].metadata == {"ds4.key": record.key}
        assert record.end == len(session.transcript)
        assert binder._bound_messages == messages
        assert [s.meta.get("subtype") for s in session.transcript.segments if s.kind == "note"] == [
            "date",
            "hints_full",
        ]
        assert notes._date_emitted and notes._hints_full_emitted and notes._hints_applied is True
        completed_notes = notes.checkpoint()
        list(session._worker.submit(SyncJob(session.transcript.tokens)))
        assert session._worker.call(native_tokens).result() == session.transcript.tokens
        assert notes.checkpoint() == completed_notes
        before = snapshot(binder, messages)
        binder.prepare(messages)
        assert snapshot(binder, messages) == before


def test_empty_replacement_projection_and_prepare_match_fresh_session() -> None:
    # Empty replacement is a valid initialized chat, not a pristine transcript.
    # A system reset must clear that flag even though there are no tokens.
    with fake_engine() as engine:
        session = engine.session()
        binder = MessageBinder(session)
        session.replace_transcript(TranscriptReplacement((), ()), reason="empty")
        messages: list[ModelMessage] = [ModelRequest([UserPromptPart("go")], metadata={"ds4.key": "go"})]
        before = snapshot(binder, messages)
        assert binder.project_request(messages) == 671
        assert binder.project_request(messages) == 671
        assert snapshot(binder, messages) == before
        binder.prepare(messages)
        assert session.transcript.chat
        assert len(session.transcript) + len(PromptBuilder(engine).assistant_prefix(session.transcript.tokens)) == 671
        with fake_engine() as control_engine:
            control = MessageBinder(control_engine.session())
            control.prepare(deepcopy(messages))
            assert binder.records() == control.records()
            assert binder.export_segments() == control.export_segments()
            assert binder._bound_messages == control._bound_messages
            assert session.transcript.tokens == control.session.transcript.tokens
            assert session.transcript.segments == control.session.transcript.segments
            native = session._worker.call(lambda e, n: (tuple(n.tokens()), n.checkpoint_valid())).result()
            assert (
                native == control.session._worker.call(lambda e, n: (tuple(n.tokens()), n.checkpoint_valid())).result()
            )
            assert session.plan() == control.session.plan()


def test_exported_provenance_is_the_persisted_value() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        binder.prepare([user("one")])
        exported = binder.export_segments()
        assert exported
        assert {type(segment) for segment in exported} == {SegmentProvenance}
        assert tuple(SegmentProvenance.from_dict(segment.to_dict()) for segment in exported) == exported


def test_reserve_overflow_marks_the_exact_response_boundary() -> None:
    with fake_engine() as engine:
        binder = MessageBinder(engine.session())
        ctx = engine.config.ctx
        # The one-token response reserve must fit; zero is the exact fit.
        assert binder.reserve_overflow(ctx - 2) == -1
        assert binder.reserve_overflow(ctx - 1) == 0
        assert binder.reserve_overflow(ctx) == 1
