"""Run opt-in native compaction, cancellation, and reserve acceptance scenarios."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai_harness.media import FileMediaStore
from pydantic_ai_harness.step_persistence import FileStepStore

from ds4py.agent_cli import open_runtime, parser

if TYPE_CHECKING:
    from ds4py.engine.lifecycle import SessionEvent
    from ds4py.runtime import AgentRuntime

MODES = {"compaction-cancel", "reserve"}


def dump(messages: list[ModelMessage]) -> object:
    return ModelMessagesTypeAdapter.dump_python(messages, mode="json")


def require(condition: object, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def require_marker(output: object, marker: str) -> None:
    if not isinstance(output, str):
        raise TypeError(f"expected text output {marker}, got {type(output).__name__}")
    require(output.strip() == marker, f"expected output {marker}, got {output!r}")


async def save_and_check(runtime: AgentRuntime, label: str) -> None:
    session_dir = runtime.store.session_dir(runtime.session_id)
    record = await runtime.save()
    snapshots = FileStepStore(session_dir / "steps", media_store=FileMediaStore(runtime.store.root / "media"))
    snapshot = await snapshots.latest_snapshot(run_id=record.run_id)
    if snapshot is None:
        raise AssertionError("native save snapshot is missing")
    require(dump(snapshot.messages) == dump(runtime.messages), "saved messages differ from runtime messages")
    require(record.tokens == len(runtime.model.session.transcript.tokens), "saved token count differs from native")
    print("saved", label, record.tokens, record.run_id, flush=True)


async def compaction_cancel(runtime: AgentRuntime) -> None:
    session_id = await runtime.new()
    print("session", session_id, flush=True)
    # The dropped turns must outweigh the generated summary, whatever its length.
    for marker in ("SEED_ONE_OK", "SEED_TWO_OK", "SEED_THREE_OK"):
        seeded = await runtime.run("word " * 1200 + f"\nReply with only {marker}.")
        require_marker(seeded.output, marker)

    before = await runtime.run("Reply with only BEFORE_COMPACTION_OK.")
    print("before", runtime.status, before.output, flush=True)
    require(runtime.status == "success", "pre-compaction run did not succeed")
    require_marker(before.output, "BEFORE_COMPACTION_OK")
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
    require(runtime.status == "success", "post-compaction continuation did not succeed")
    require_marker(continued.output, "CONTINUED_AFTER_COMPACTION_OK")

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
    require(runtime.status == "success", "automatic compaction follow-up did not succeed")
    require_marker(automatic_result.output, "AUTO_COMPACTION_OK")
    require_marker(followup_result.output, "AFTER_THRESHOLD_COMPACTION_OK")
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
    require(runtime.status == "success", "post-cancellation recovery did not succeed")
    require_marker(recovered.output, "AFTER_CANCEL_OK")
    await save_and_check(runtime, "post-cancellation recovery")


RESERVE_FREE = 768
# The reserve reply must outlast the room left for it and still fit the turn
# budget after recovery, so this scenario uses a wider budget than 1024.
RESERVE_COUNT = 400


async def seed_compacted_history(runtime: AgentRuntime) -> None:
    """Create a small compacted history so the reserve prompt still fits.

    A post-run home already contains the long prompt and cannot be rerun. Replaying
    the whole cancellation scenario leaves too few tokens for the reserve prompt,
    so seed a compact tail and compact it into a summary plus recent turns.
    """
    session_id = await runtime.new()
    print("session", session_id, flush=True)
    for marker in ("SEED_ONE_OK", "SEED_TWO_OK", "SEED_THREE_OK", "SEED_FOUR_OK"):
        seeded = await runtime.run(f"Reply with only {marker}.")
        require_marker(seeded.output, marker)
    result = await runtime.compact()
    used = len(runtime.model.session.transcript.tokens)
    words = runtime.context_size - used - RESERVE_FREE
    print("seeded", result.dropped, result.kept, result.generated_tokens, used, words, flush=True)
    require(result.dropped > 0, "reserve seed compaction dropped no messages")
    require(words > RESERVE_FREE, f"reserve seed left {used} tokens; the reserve prompt cannot fit")
    await save_and_check(runtime, "reserve seed")


async def add_droppable_history(runtime: AgentRuntime, markers: tuple[str, ...]) -> int:
    """Add recent turns that reserve compaction can drop to make room.

    Reserve only triggers when one new prompt nearly fills the context, so the new
    prompt itself cannot be shrunk. Recovery can still free room by summarizing or
    dropping these older turns, which is what this scenario needs to exercise.
    """
    start = len(runtime.model.session.transcript.tokens)
    for marker in markers:
        filled = await runtime.run("word " * 1200 + f"\nReply with only {marker}.")
        require_marker(filled.output, marker)
    return len(runtime.model.session.transcript.tokens) - start


async def reserve(runtime: AgentRuntime) -> None:
    await seed_compacted_history(runtime)
    droppable = await add_droppable_history(runtime, ("DROP_ONE_OK", "DROP_TWO_OK", "DROP_THREE_OK"))
    events: list[SessionEvent] = []
    runtime.model.session.on_event(events.append, kinds={"compaction_finished"})
    words = runtime.context_size - len(runtime.model.session.transcript.tokens) - RESERVE_FREE
    print("droppable", droppable, "words", words, flush=True)
    require(droppable > RESERVE_FREE, f"only {droppable} droppable tokens; recovery could not free room")
    require(words > 0, f"only {words} words left for the reserve prompt; it cannot reach the reserve")
    prompt = (
        "word " * words
        + f"\nCount from one to {RESERVE_COUNT}, one number per line, then write NATIVE_RESERVE_OK on its own line."
    )
    result = await runtime.run(prompt)
    print("reserve-events", [event.payload for event in events], flush=True)
    print("reserve-result", runtime.status, result.output, len(runtime.model.session.transcript.tokens), flush=True)
    require(
        any(
            event.payload.get("reason") == "reserve" and event.payload.get("outcome") == "compacted" for event in events
        ),
        "response-reserve compaction did not complete",
    )
    require(runtime.status == "success", "response-reserve run did not succeed")
    require(
        isinstance(result.output, str) and "NATIVE_RESERVE_OK" in result.output,
        "response-reserve output marker is missing",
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
