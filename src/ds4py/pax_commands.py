"""Pax commands backed by the native ds4 runtime."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from pydantic_ai_pax.plugins import Command

from ds4py.errors import EngineError

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic_ai_pax.plugins import Conversation

    from ds4py.pax_status import DS4Status
    from ds4py.runtime import AgentRuntime


def native_commands(
    runtime: AgentRuntime,
    conversation: Conversation,
    status: DS4Status,
    interrupt: Callable[[], bool],
    turn_active: Callable[[], bool],
) -> list[Command]:
    """Expose native state through Pax without duplicating its usage command."""

    async def compact(args: list[str]) -> str:
        if args:
            raise ValueError("Usage: /compact")
        try:
            result = await runtime.compact()
        except EngineError:
            # EngineError cannot follow a native rewrite: rejection and pre-commit
            # summary failures leave the binder and messages untouched, so the live
            # runtime still matches Pax. Every other failure re-adopts the Pax head
            # because that is no longer true.
            raise
        except BaseException:
            with suppress(BaseException):
                await runtime.adopt_host_conversation(conversation.conversation_id, conversation.messages)
            raise
        if not result.dropped:
            return result.describe()
        try:
            await conversation.commit_messages(list(runtime.messages))
        except BaseException:
            with suppress(BaseException):
                await runtime.adopt_host_conversation(conversation.conversation_id, conversation.messages)
            raise
        await runtime.save()
        return result.describe()

    def context(args: list[str]) -> str:
        if args:
            raise ValueError("Usage: /context")
        return status.context_report()

    def interrupt_turn(args: list[str]) -> str:
        if args:
            raise ValueError("Usage: /interrupt")
        return "Interruption requested" if interrupt() else "No running turn"

    def engine(args: list[str]) -> str:
        if args:
            raise ValueError("Usage: /engine")
        return status.engine_report()

    return [
        Command(
            name="compact",
            description="Compact the current history with the native ds4 engine",
            handler=compact,
            live=True,
        ),
        Command(
            name="context",
            description="Show native context use and compaction status",
            handler=context,
            during_turn=True,
        ),
        Command(
            name="interrupt",
            description="Cancel the running turn",
            handler=interrupt_turn,
            available=turn_active,
            during_turn=True,
        ),
        Command(
            name="engine",
            description="Show native engine status and the latest turn error",
            handler=engine,
            during_turn=True,
        ),
    ]
