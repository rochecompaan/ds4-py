import asyncio
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import BaseModel, ValidationError
from pydantic_ai import messages as ai_messages
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from test_runtime import fake_engine, make_model, project_dir, scripted_rounds

from ds4py._pydantic_ai_compat import legacy_retry_prompt
from ds4py.binding_provenance import PreparedProvenance, message_content_hash, prepare_provenance
from ds4py.message_metadata import DS4_KEY
from ds4py.runtime import AgentRuntime
from ds4py.runtime_persistence import DS4FileStepStore, build_save_snapshot
from ds4py.store import SegmentProvenance, SessionStore


def test_structured_legacy_validation_retry_switches_to_exact_kv(tmp_path: Path) -> None:
    """Migration must not erase repeated raw inputs needed by the legacy content hash."""
    project = project_dir(tmp_path)
    store = SessionStore(tmp_path / "home")

    class Arguments(BaseModel):
        first: int
        second: int

    try:
        Arguments(first="same-invalid", second="same-invalid")
    except ValidationError as error:
        retry_type = vars(ai_messages)["RetryPromptPart"]
        retry = retry_type.from_error(
            error,
            tool_name="calculate",
            tool_call_id="structured-retry",
        )
    else:  # pragma: no cover - the fixture requires two validation failures
        raise AssertionError("invalid integer arguments unexpectedly validated")

    old = [
        ModelResponse(
            [
                ToolCallPart(
                    "calculate", {"first": "same-invalid", "second": "same-invalid"}, tool_call_id="structured-retry"
                )
            ],
            metadata={DS4_KEY: "structured-response"},
        ),
        ModelRequest([retry], metadata={DS4_KEY: "structured-retry"}),
    ]
    assert len(retry.content) == 2
    assert retry.content[0]["input"] == retry.content[1]["input"] == "same-invalid"

    with fake_engine(script=scripted_rounds("unused")) as engine:
        runtime = AgentRuntime(make_model(engine), project, store=store)

        async def save_legacy() -> tuple[str, tuple[int, ...]]:
            runtime.model.binder.prepare(old)
            runtime._messages = old
            await runtime.save()
            return runtime.session_id, runtime.model.session.transcript.tokens

        try:
            session_id, saved_tokens = asyncio.run(save_legacy())
        finally:
            asyncio.run(runtime.close())

    with fake_engine(script=scripted_rounds("next answer")) as engine:
        restored = AgentRuntime(make_model(engine), project, store=store)

        async def switch_legacy() -> None:
            await restored.switch(session_id)
            assert restored.model.session.transcript.tokens == saved_tokens
            part = restored.messages[1].parts[0]
            assert isinstance(part, ToolReturnPart)
            assert part.outcome == "retried"
            content = cast("list[dict[str, Any]]", part.content)
            assert content[0]["input"] == "same-invalid"
            assert "input" not in content[1]

        try:
            asyncio.run(switch_legacy())
        finally:
            asyncio.run(restored.close())

    events = (store.session_dir(session_id) / "events.jsonl").read_text()
    assert '"restore_path":"kv"' in events.replace(" ", "")


@pytest.mark.parametrize("tool_name", ["read", None])
def test_snapshot_store_preserves_legacy_retry_provenance(tmp_path: Path, tool_name: str | None) -> None:
    old = ModelRequest(
        [legacy_retry_prompt("try again", tool_name=tool_name, tool_call_id="legacy-call")],
        metadata={DS4_KEY: "legacy-retry"},
    )
    legacy_hash = message_content_hash(old)
    segment = SegmentProvenance(0, 1, "tool", "legacy-retry", legacy_hash, "test")

    async def scenario() -> PreparedProvenance:
        store = DS4FileStepStore(tmp_path / "steps")
        await store.save_snapshot(build_save_snapshot(run_id="legacy-run", session_id="legacy", messages=[old]))
        snapshots = await store.list_snapshots(run_id="legacy-run", include_interrupted=True)
        assert len(snapshots) == 1
        migrated = snapshots[0].messages
        assert migrated[0].parts[0].part_kind != "retry-prompt"
        return prepare_provenance(migrated, [segment], loaded=1)

    prepared = asyncio.run(scenario())

    assert prepared.records[0].content_hash == legacy_hash
    assert prepared.bound_messages[0].parts[0].part_kind != "retry-prompt"


@pytest.mark.parametrize("tool_name", ["read", None])
def test_legacy_retry_metadata_stays_with_its_own_snapshot(tmp_path: Path, tool_name: str | None) -> None:
    old = ModelRequest(
        [legacy_retry_prompt("try again", tool_name=tool_name, tool_call_id="legacy-call")],
        metadata={DS4_KEY: "legacy-retry"},
    )
    legacy_hash = message_content_hash(old)
    segment = SegmentProvenance(0, 1, "tool", "legacy-retry", legacy_hash, "test")

    async def scenario() -> list[PreparedProvenance]:
        store = DS4FileStepStore(tmp_path / "steps")
        await store.save_snapshot(build_save_snapshot(run_id="legacy-run", session_id="legacy", messages=[old]))
        first = await store.latest_snapshot(run_id="legacy-run", include_interrupted=True)
        assert first is not None
        await store.save_snapshot(
            build_save_snapshot(run_id="legacy-run", session_id="legacy", messages=first.messages)
        )
        snapshots = await store.list_snapshots(run_id="legacy-run", include_interrupted=True)
        assert len(snapshots) == 2
        return [prepare_provenance(snapshot.messages, [segment], loaded=1) for snapshot in snapshots]

    prepared = asyncio.run(scenario())

    assert [item.records[0].content_hash for item in prepared] == [legacy_hash, legacy_hash]


@pytest.mark.parametrize("tool_name", ["read", None])
def test_legacy_retry_save_switches_and_continues(tmp_path: Path, tool_name: str | None) -> None:
    project = project_dir(tmp_path)
    store = SessionStore(tmp_path / "home")
    response_part = (
        ToolCallPart("read", {}, tool_call_id="legacy-call") if tool_name is not None else TextPart("first answer")
    )
    old = [
        ModelResponse([response_part], metadata={DS4_KEY: "legacy-response"}),
        ModelRequest(
            [legacy_retry_prompt("try again", tool_name=tool_name, tool_call_id="legacy-call")],
            metadata={DS4_KEY: "legacy-retry"},
        ),
    ]
    with fake_engine(script=scripted_rounds("unused")) as engine:
        runtime = AgentRuntime(make_model(engine), project, store=store)

        async def save_legacy() -> str:
            runtime.model.binder.prepare(old)
            runtime._messages = old
            await runtime.save()
            return runtime.session_id

        try:
            session_id = asyncio.run(save_legacy())
        finally:
            asyncio.run(runtime.close())

    with fake_engine(script=scripted_rounds("next answer")) as engine:
        restored = AgentRuntime(make_model(engine), project, store=store)

        async def continue_legacy() -> None:
            await restored.switch(session_id)
            assert restored.messages[1].parts[0].part_kind != "retry-prompt"
            result = await restored.run("continue")
            assert result.output == "next answer"

        try:
            asyncio.run(continue_legacy())
        finally:
            asyncio.run(restored.close())
