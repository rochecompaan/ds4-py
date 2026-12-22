"""The one registered context owner for tool overflow and reserve recovery."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, override

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelRequest, ToolReturn, ToolReturnPart

from ds4py.errors import ContextExhausted, EngineError
from ds4py.summary_usage import summary_usage

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models import ModelRequestContext
    from pydantic_ai.tools import RunContext, ToolDefinition
    from pydantic_ai_harness.step_persistence import FileStepStore

    from ds4py.binding import MessageBinder
    from ds4py.capabilities.compaction import LLMCompaction
    from ds4py.context_paging.history import RestoreBoundary
    from ds4py.context_paging.selection import ContextCutFrontier
    from ds4py.engine.reserve import ReserveOperations

type ContextOwnerFactory = Callable[[MessageBinder, LLMCompaction], ContextStrategy]

TOOL_RESULT_DOES_NOT_FIT = "Tool error: tool result still does not fit"


@dataclass(frozen=True)
class ContextRequest:
    """The exact room a selected owner must make for one trigger."""

    needed_tokens: int
    reason: Literal["tool_result", "reserve"]
    operations: ReserveOperations | None = None


@dataclass(frozen=True)
class RoomResult:
    """Owner diagnostics and legacy usage; callers verify the exact projection."""

    made_room: bool
    generated_tokens: int = 0


@dataclass(frozen=True)
class ContextComposition:
    """Select one automatic owner; manual compaction remains available."""

    owner: ContextStrategy | ContextOwnerFactory | None = None

    @classmethod
    def rolling(
        cls,
        *,
        enabled: bool | None = None,
        token_budget: int | None = None,
        trim_to: int | None = None,
    ) -> ContextComposition:
        """Compose RollingWindow through the default builder's owner factory."""

        def build(binder: MessageBinder, compactor: LLMCompaction) -> ContextStrategy:
            from ds4py.capabilities.rolling_window import RollingWindow  # noqa: PLC0415 - Avoid the owner/base-class import cycle.

            return RollingWindow(
                binder,
                disabled_owner=compactor,
                enabled=enabled,
                token_budget=token_budget,
                trim_to=trim_to,
            )

        return cls(owner=build)


def usage_charge(ctx: RunContext[object]) -> Callable[[int], None]:
    """Charge private summary output to the harness request usage."""

    def charge(tokens: int) -> None:
        ctx.usage.output_tokens += tokens

    return charge


class ContextStrategy(AbstractCapability, ABC):
    """One capability owns the shared tool fit check and the reserve response hook.

    ``make_room`` mutates the supplied request message list in place and returns
    only the shared fit result, never a second message view. ``reserve_messages``
    selects an existing authority (the request view by default); persistent
    owners may instead select canonical harness history. Neither creates a
    second canonical history or changes the other owner's selection.

    Set ``reserve_operations = True`` to receive strict operations through
    ``ContextRequest.operations`` during reserve recovery. Raw Session calls
    then reject mid-round; use the handle's sync/retained async methods instead.
    False preserves the legacy direct/naked-to_thread adapter and its documented
    child-executor ambiguity. LLMCompaction subclasses inherit True and must
    explicitly opt out with False if they still use raw Session calls.
    """

    reserve_operations: bool = False

    def __init__(self, binder: MessageBinder) -> None:
        self.binder = binder

    @property
    def enabled(self) -> bool:
        """Whether this owner can restore an exact saved request view."""
        return False

    @property
    def supports_context_paging(self) -> bool:
        """Whether frontends should expose the context-paging command."""
        return False

    def initialize(self, *, project_dir: Path, store_root: Path, project_trusted: bool) -> None:
        """Resolve owner settings after the runtime and session event bus exist."""
        del project_dir, store_root, project_trusted

    def refresh(self) -> None:
        """Replay current owner status and warnings to a newly subscribed frontend."""

    def command(self, action: str | None) -> str:
        """Inspect or change owner policy while the runtime is idle."""
        del action
        raise EngineError("context paging is unavailable for the selected context owner")

    async def statistics(self, *, store: FileStepStore, session_dir: Path) -> str:
        """Render owner statistics through the runtime's public store adapter."""
        del store, session_dir
        raise EngineError("context paging is unavailable for the selected context owner")

    def adopt_history(self, canonical_messages: Sequence[ModelMessage]) -> None:
        """Observe the runtime's authoritative history after terminal run adoption."""
        del canonical_messages

    def history_for_harness(self, canonical_messages: Sequence[ModelMessage]) -> list[ModelMessage]:
        """Prepare canonical history for harness normalization without changing its source."""
        return list(canonical_messages)

    def view_for_save(self) -> tuple[ModelMessage, ...] | None:
        """Return the bound request view needed for exact restore, when one exists."""
        return None

    def restore_state(
        self,
        canonical_messages: Sequence[ModelMessage],
        frontier: ContextCutFrontier | None = None,
        *,
        restore_boundary: RestoreBoundary | None = None,
    ) -> None:
        """Adopt owner state after a session restore or reset."""
        del canonical_messages, frontier, restore_boundary

    def reset_after_fork(self) -> None:
        """Reset owner policy state after a fork while retaining canonical identity and KV."""

    @abstractmethod
    async def make_room(self, messages: list[ModelMessage], request: ContextRequest) -> RoomResult:
        """Mutate the selected history; the caller measures whether it now fits."""

    @override
    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Keep keyed canonical boundaries instead of the harness's merged view."""
        await self.resolve_media(ctx.messages)
        request_context.messages = ctx.messages
        await self._fit_pending_results(ctx, request_context)
        return request_context

    async def resolve_media(self, messages: list[ModelMessage]) -> None:
        """Resolve media-backed ``ImageUrl`` parts before any projection or render.

        Every context owner calls this from its ``before_model_request`` hook, so
        media is resolved exactly once at the earliest common seam (before the
        default projection and the RollingWindow selection). The shared session
        media store, copy-on-resolve, and caller-list identity are preserved.
        """
        media_store = getattr(self.binder.session, "media_store", None)
        if media_store is not None:
            from ds4py.media import resolve_media_backed_urls  # noqa: PLC0415 - Keep the media import out of the capability's import path.

            await resolve_media_backed_urls(messages, media_store)

    async def _fit_pending_results(self, ctx: RunContext[object], request_context: ModelRequestContext) -> None:
        """Check the complete grouped request before it can enter the transcript."""
        if not ctx.messages or not isinstance(pending := ctx.messages[-1], ModelRequest):
            return
        results: list[ToolReturnPart] = [part for part in pending.parts if isinstance(part, ToolReturnPart)]
        if not results:
            return

        def needed() -> int:
            return self._needed_for_request(ctx.messages, request_context)

        overflow = needed()
        if overflow <= 0:
            return
        room = await self._recover_room(ctx, overflow)
        # Compaction may replace the message objects, so select from live history.
        pending = ctx.messages[-1]
        results = [part for part in pending.parts if isinstance(part, ToolReturnPart)]
        self._reject_until_fit(results, room, needed)

    def request_messages(
        self, request_messages: list[ModelMessage], run_context: RunContext[object] | None
    ) -> list[ModelMessage]:
        """Materialize an ordinary request after harness normalization."""
        del run_context
        return request_messages

    def reserve_messages(
        self, request_messages: list[ModelMessage], run_context: RunContext[object] | None
    ) -> list[ModelMessage]:
        """Custom/view-only owners recover within the actual model request view."""
        return request_messages

    def record_response(self, response: ModelResponse) -> None:
        """Attach owner-specific request provenance to the final canonical response."""
        del response

    def _tool_return_part(self, call: ToolCallPart, result: object) -> ToolReturnPart:
        content = result.return_value if isinstance(result, ToolReturn) else result
        return ToolReturnPart(call.tool_name, content, tool_call_id=call.tool_call_id)

    def _needed_for_request(self, messages: Sequence[ModelMessage], request_context: ModelRequestContext) -> int:
        """Measure the effective configured projection, not the old bound chat."""
        params = request_context.model_request_parameters
        count = self.binder.project_request(
            messages,
            tools=params.declared_tool_defs.values(),
            instructions=self.binder.instructions_for_request(messages, params),
        )
        return self.binder.reserve_overflow(count)

    def _needed_for_chat(self, messages: Sequence[ModelMessage]) -> int:
        """Measure the strict bound projection; after-tool calls require a prepared chat."""
        count = self.binder.project_request(messages, bound=True)
        return self.binder.reserve_overflow(count)

    async def _recover_room(self, ctx: RunContext[object], needed_tokens: int) -> RoomResult:
        """Run the one owner attempt and account for its summary output once."""
        with summary_usage(self.binder.session, usage_charge(ctx)) as attempt:
            room = await self.make_room(ctx.messages, ContextRequest(needed_tokens, "tool_result"))
            attempt.report_legacy(room.generated_tokens)
        return room

    def _reject_until_fit(self, results: Sequence[ToolReturnPart], room: RoomResult, needed: Callable[[], int]) -> None:
        """Reject trailing live results until the complete request fits exactly.

        An explicit owner failure forces the first rejection even when the
        complete request currently fits; subsequent rejections are minimal.
        """
        for rejected, part in enumerate(reversed(results)):
            if (room.made_room or rejected > 0) and needed() <= 0:
                return
            part.content = TOOL_RESULT_DOES_NOT_FIT
        if needed() > 0:
            raise ContextExhausted("pending tool errors do not fit the context")

    @override
    async def after_tool_execute(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, object],
        result: object,
    ) -> object:
        """Ask this owner for room before an oversized tool result enters history."""
        part = self._tool_return_part(call, result)
        candidate = ModelRequest([part])
        needed = self._needed_for_chat([*ctx.messages, candidate])
        if needed <= 0:
            return result
        room = await self._recover_room(ctx, needed)

        def still_needed() -> int:
            return self._needed_for_chat([*ctx.messages, candidate])

        rejected = not room.made_room or still_needed() > 0
        self._reject_until_fit([part], room, still_needed)
        return TOOL_RESULT_DOES_NOT_FIT if rejected else result
