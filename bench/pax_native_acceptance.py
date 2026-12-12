"""Run opt-in native compaction, cancellation, and reserve acceptance scenarios."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai_harness.step_persistence import FileStepStore

from ds4py.agent_cli import open_runtime, parser

if TYPE_CHECKING:
    from ds4py.engine.lifecycle import SessionEvent
    from ds4py.runtime import AgentRuntime

SESSION_ID = "d33a8fc8-8b8c-4641-b469-acd38b2c9c92"
MODES = {"compaction-cancel", "reserve"}


def dump(messages: list[ModelMessage]) -> object:
    return ModelMessagesTypeAdapter.dump_python(messages, mode="json")


def require(condition: object, message: str) -> None:
    if not condition:
        raise AssertionError(message)


async def save_and_check(runtime: AgentRuntime, label: str) -> None:
    session_dir = runtime.store.session_dir(SESSION_ID)
    record = await runtime.save()
    snapshots = FileStepStore(session_dir / "steps")
    snapshot = await snapshots.latest_snapshot(run_id=record.run_id)
    if snapshot is None:
        raise AssertionError("native save snapshot is missing")
    require(dump(snapshot.messages) == dump(runtime.messages), "saved messages differ from runtime messages")
    require(record.tokens == len(runtime.model.session.transcript.tokens), "saved token count differs from native")
    print("saved", label, record.tokens, record.run_id, flush=True)


async def compaction_cancel(runtime: AgentRuntime) -> None:
    events: list[SessionEvent] = []
    runtime.model.session.on_event(events.append)
    await runtime.switch(SESSION_ID)

    before = await runtime.run("Reply with only BEFORE_COMPACTION_OK.")
    print("before", runtime.status, before.output, flush=True)
    old_tokens = len(runtime.model.session.transcript.tokens)
    result = await runtime.compact()
    new_tokens = len(runtime.model.session.transcript.tokens)
    require(result.dropped > 0, "manual compaction dropped no messages")
    require(new_tokens < old_tokens, "manual compaction did not reduce native tokens")
    print("manual", old_tokens, new_tokens, result.dropped, result.generated_tokens, flush=True)
    await save_and_check(runtime, "manual compaction")

    continued = await runtime.run("Reply with only CONTINUED_AFTER_COMPACTION_OK.")
    require(bool(runtime.model.session.transcript.tokens), "native transcript is empty after continuation")
    print("continued", runtime.status, continued.output, flush=True)

    automatic: list[SessionEvent] = []
    runtime.model.session.on_event(automatic.append, kinds={"compaction_finished"})
    long_prompt = "word " * 27000 + "\nReply with only AUTO_COMPACTION_OK."
    automatic_result = await runtime.run(long_prompt)
    followup_result = await runtime.run("Reply with only AFTER_THRESHOLD_COMPACTION_OK.")
    print("automatic-events", [event.payload for event in automatic], flush=True)
    print(
        "automatic",
        runtime.status,
        automatic_result.output,
        followup_result.output,
        len(runtime.model.session.transcript.tokens),
        flush=True,
    )
    require(
        any(
            event.payload.get("reason") in {"threshold", "reserve"} and event.payload.get("outcome") == "compacted"
            for event in automatic
        ),
        "automatic compaction did not complete",
    )
    await save_and_check(runtime, "automatic threshold compaction")

    task = asyncio.create_task(runtime.run("Count from one to one thousand."))
    await asyncio.sleep(2)
    runtime.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("native cancellation did not cancel the active run")
    print("cancelled", runtime.status, flush=True)
    require(runtime.status == "interrupted", "cancelled runtime did not become interrupted")

    recovered = await runtime.run("Reply with only AFTER_CANCEL_OK.")
    print("recovered", runtime.status, recovered.output, flush=True)
    await save_and_check(runtime, "post-cancellation recovery")


async def reserve(runtime: AgentRuntime) -> None:
    events: list[SessionEvent] = []
    runtime.model.session.on_event(events.append, kinds={"compaction_finished"})
    await runtime.switch(SESSION_ID)
    prompt = "word " * 29320 + "\nReply with only NATIVE_RESERVE_OK."
    result = await runtime.run(prompt)
    print("reserve-events", [event.payload for event in events], flush=True)
    print("reserve-result", runtime.status, result.output, len(runtime.model.session.transcript.tokens), flush=True)
    require(
        any(
            event.payload.get("reason") == "reserve" and event.payload.get("outcome") == "compacted" for event in events
        ),
        "response-reserve compaction did not complete",
    )
    await save_and_check(runtime, "response reserve")


def main() -> None:
    if not sys.argv[1:] or sys.argv[1] not in MODES:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} [{'|'.join(sorted(MODES))}] [ds4 options]")
    mode = sys.argv.pop(1)
    args = parser().parse_args()
    with open_runtime(args, Path.cwd()) as runtime:
        scenario = compaction_cancel if mode == "compaction-cancel" else reserve
        asyncio.run(scenario(runtime))


if __name__ == "__main__":
    main()
