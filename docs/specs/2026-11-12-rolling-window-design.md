# RollingWindow full-parity design

**Status:** proposed

**Parity baseline:** `pi-context-paging` v0.3.11, commit
`4409e5e4ffa0b626c11e72afe666f0b6e55a0e5f`.

The baseline's `README.md`, `docs/architecture.md`, source, and tests are the
normative behavior reference. This document specifies how that behavior maps to
ds4-py. Where the two conflict, this document wins; otherwise full behavioral
parity is required, including the later correctness and usability fixes. The
only approved exception is native image attachment, which M5 ships: a
vision-capable engine returns a real `BinaryImage`, and a non-vision engine
keeps the explicit M5 refusal (below).

## Intent

Add a rolling, view-only context strategy that keeps long sessions useful
without summarizing or deleting their history. Port the complete behavior of
`pi-context-paging`, not only the earlier M4 summary. Exact ds4 token accounting
and KV binding replace Pi's estimates, while the stable-cut, recovery, privacy,
notice, persistence, command, and statistics contracts remain intact.

## Goals

- Provide `RollingWindow` as an alternative automatic `ContextStrategy` selected
  through `ContextComposition`.
- Keep canonical harness history unchanged and send a bounded request view.
- Preserve stable, forward-only cuts and append-only KV reuse between advances.
- Recover public history exactly through all four baseline tools and their
  current bounded output protocol.
- Preserve task context through the current conversation-bearing paging notice.
- Handle tool overflow, reserve pauses, interruptions, save/restore, and forks.
- Provide the baseline settings, `/context-paging` command, footer status, and
  read-only statistics with ds4-native storage and usage.
- Make the context extension conformance items executable against `FakeNative`.

## Non-goals

- A Node process, TypeScript runtime, HTTP service, or second model session.
- A second canonical history or an events-derived history.
- Porting Pi's evaluation harness, Claude bridge, npm packaging, or provider
  plugins.
- Adding branch navigation, interactive model selection, bookmarks, web tools,
  or subagents.
- Saving sessions that contain images was deferred to M5; M5 now saves
  image-conditioned sessions payload-less (`payload_bytes=0`, no KV) and replays
  them through the multimodal path.
- Native image attachment from `read_context_output(mode="image")` was the
  approved M5 exception; image metadata, handles, privacy, and search behavior
  are in scope here, and M5 now returns a real `BinaryImage` on vision engines
  (below).
- Bit-identical token counts across different tokenizers. Parity applies to the
  selection and recovery contracts; ds4's own exact rendered counts govern its
  budget and KV behavior.

## Approved image-scope exception

The baseline milestone implements all image metadata and exact public part
handles, including image-safe search, previews, JSON, and part lists. Image
bytes and base64 are never serialized into text. A valid explicit
`read_context_output(mode="image")` request follows the multimodal path: on a
vision-capable engine it returns the recovered attachment as a real
`BinaryImage`, and on a non-vision engine it keeps the explicit
`EngineError("image recovery requires M5 vision support")`. Invalid handles and
non-image selections retain their baseline validation errors. Image-conditioned
sessions save payload-less and replay through the multimodal path, never through
the image-unaware text KV fast path.

## Anti-goals

- A minimal FIFO window without stable frontiers, protected overflow, recovery
  exclusions, crash recovery, or bounded read-back.
- Recalculating eviction on every request or restoring evicted history merely
  because later input became smaller.
- Returning thinking, signatures, paging implementation chatter, or base64 image
  data through recovery.
- Writing notices or request-only recovery replacements into canonical history.
- Using character-length estimates for budget, reserve, or binding decisions.

## Constraints

- Use the existing `MessageBinder`, `PromptBuilder`, `Session`, `Session.state`,
  `FileStepStore`, event bus, command registry, and status events.
- Exactly one registered automatic context owner handles request fitting and
  reserve recovery. Manual `/compact` remains a separate concrete service.
- Register recovery tools from agent construction, including while paging is
  disabled, so enabling or disabling never changes the tool set or forces a
  prefill by itself.
- Keep public modules focused. Selection, history projection, public recovery,
  output paging, tool adaptation, settings, and statistics are separate changes.
  `capabilities/rolling_window.py` orchestrates these modules; it does not
  reimplement their policy. No file may cross 1,000 lines; extract a cohesive
  responsibility instead.
- Centralize `ds4.*` metadata keys in `message_metadata.py`. Extend
  `binding_provenance.py` for key/hash/segment and request-view validation rather
  than implementing a parallel validator in `context_paging`.
- Use precise domain types, `TypeIs`, PEP 695 syntax, and safe lint fixes only.
- Start every behavioral change with a focused failing test and observe RED.
- Keep v1 save records readable and preserve existing LLMCompaction behavior.

## Approaches

### Behavior-first native port — selected

Port observable algorithms and protocols into focused Python modules connected
to ds4's existing ownership boundaries. Use language-neutral differential
fixtures from the pinned TypeScript baseline where message and token models
allow direct comparison. Add ds4-native integration tests for exact rendering,
KV, persistence, reserve recovery, and lifecycle.

This preserves the later fixes without duplicating binder, persistence, or
runtime responsibilities.

### Module-by-module transliteration — rejected

Copying each TypeScript function and file shape would simplify source diffs but
would import Pi message shapes, provider calibration, and lifecycle ownership
into Python. It would make integration harder and create parallel binding and
history mechanisms.

## Architecture

Add a `ds4py.context_paging` package for deterministic policy and recovery, and
one capability adapter in `ds4py.capabilities.rolling_window`.

| Module | Responsibility |
| --- | --- |
| `message_metadata.py` | The single registry for `ds4.*` message metadata keys and their typed marker values |
| `binding_provenance.py` | Canonical key/hash/part validation, segment provenance, and validated request-view-to-canonical mappings |
| `binding_projection.py` | Immutable exact request projections and token-unit spans |
| `context_paging/settings.py` | `RollingWindowSettings`, pure settings resolution, positive-integer validation, effective budget/target arithmetic |
| `context_paging/history.py` | Immutable canonical history/exchange records and their validation/projection; restored-view frontier derivation from validated provenance |
| `context_paging/public_history.py` | Public DTOs and recovery projection, privacy filtering, paging/nested-paging exclusion, metadata and file/tool/failure filters |
| `context_paging/selection.py` | Cut frontiers, selection state/results, `SelectionMeter`, stable-cut policy, protected overflow and recovery modes |
| `context_paging/meter.py` | The `RequestMeter` adapter from selection to exact binder projection; no cache or selection policy |
| `context_paging/notice.py` | `PagingNotice`, frozen notices, copied evicted conversation, clipping and continuation handles |
| `context_paging/text_units.py` | Shared UTF-16 length, offset, and slicing operations that never split surrogate pairs |
| `context_paging/estimates.py` | Shared display-only text/image unit estimates, including four units per token and 4,800 units per image |
| `context_paging/navigator.py` | Cached public search corpus, stable IDs and sequences, search/browse/load |
| `context_paging/recovery_parts.py` | Baseline-compatible public JSON shapes, JSON Pointer selection, part descriptions and image metadata |
| `context_paging/recovery_response.py` | Serialized UTF-8 byte budgets, deferred loads, plain-text/JSON pages, and continuation handles using `text_units.py` |
| `context_paging/tools.py` | Four tool functions, strict schemas, disabled refusal, Pydantic `ToolReturn`, and `BinaryImage` image recovery (explicit error on non-vision engines) |
| `context_paging/stats.py` | Read-only saved-history, latest-request, and cache statistics through an explicit snapshot-store provider |
| `capabilities/rolling_window.py` | Capability hooks, selected-view state, toolset registration, and disabled-owner delegation only |
| `capabilities/rolling_window_session.py` | Settings, lifecycle, command, status, and statistics adaptation without TUI imports |
| `runtime_persistence.py` | Pure save snapshot/record construction from explicit values; no runtime host interface or session orchestration |
| `runtime_restore.py` | Restore-case selection and request-view/canonical validation planning alongside the existing restore helpers |

The deterministic modules do not import the TUI, native worker, runtime, or
filesystem. The capability and small store adapters own those effects.
`AgentRuntime` retains save/switch/new/fork orchestration, activity claims,
store/native I/O, identity hooks, and state transitions. Owner-specific history,
save-view, restore, refresh, and statistics behavior uses `ContextStrategy`
hooks with no-op or unsupported defaults; the runtime does not type-test
`RollingWindow`. `runtime_persistence.py` contains only pure snapshot/record
builders with explicit inputs;
`runtime_restore.py` owns pure restore-case and validation planning. Do not add
a `PersistenceHost` protocol or another interface mirroring `AgentRuntime`.

## Public history and stable identity

`HistorySource` reads the runtime's canonical `ctx.messages`; it never treats
`request_context.messages`, `events.jsonl`, or KV segments as history. Immutable
history projections reference canonical content but do not form a second stored
ledger.

Map messages as follows:

- A keyed `ModelRequest` with user content becomes one user history item. Its
  public DTO retains the baseline `/userMessage/content` shape.
- A keyed `ModelResponse` and its immediately following matching
  `ToolReturnPart`/`RetryPromptPart` results become one atomic model-turn item.
  Its public DTO retains `/assistantMessage/content/<original index>` and tool
  result paths. Omitted assistant slots preserve original indices.
- System and instruction parts belong to the resident prefix. A request envelope
  may retain active injected instructions as in the baseline.
- Tool calls and results match by `tool_call_id`. Duplicate, orphan, and
  mismatched live exchanges fail with the baseline error codes. Incomplete
  exchanges follow this table instead of one blanket failure rule:

  | Exchange | Request selection | Public recovery |
  | --- | --- | --- |
  | Newest normal incomplete exchange | Keep the protected active request | Omit until it completes |
  | Older normal incomplete exchange | Fail `INCOMPLETE_TOOL_RESULTS` | Fail `INCOMPLETE_TOOL_RESULTS` |
  | Live aborted/error exchange | Normalize it out of request candidates | Retain it with failure metadata |
  | Restore-discovered incomplete exchange | Classify it at the restore boundary | Retain it as interrupted |

- Failure is true only for an aborted/error/interrupted response, tool outcome
  `failed`, `denied`, or `interrupted`, a `RetryPromptPart` error result, or a
  restore-discovered interruption. A normal length-capped response with
  `state='incomplete'` is not by itself a failure. No synthetic tool result is
  created.
- Only restore-like boundaries (`switched` and `forked`) may classify newly
  found incomplete saved exchanges as interrupted and retain them for recovery.
  Later user messages must not make those exchanges fatal.

`metadata['ds4.key']` supplies history IDs. A model-turn ID is the response key;
a tool-call ID disambiguates a cut within a turn. Recovery sequence numbers are
projection positions, not persistent identifiers.

The public projection:

- permits user content, assistant `TextPart`, ordinary `ToolCallPart`, and
  ordinary tool results;
- omits `ThinkingPart`, signatures, provider-private values, unknown assistant
  part types, and all four paging calls/results;
- removes provider signatures from retained public calls without rewriting
  arguments or text;
- hides paging-only turns and retains ordinary work in mixed turns;
- reads host wrappers from each `ToolReturnPart.metadata['nestedCalls']` when an
  embedding application supplies them; ds4 does not synthesize that metadata.
  This per-result location identifies the wrapper within a mixed turn. Hide a
  wrapper only when its complete value shows every nested call is a paging call,
  preserving ordinary results and mixed, malformed, or absent wrappers;
- never recursively strips application-owned fields or text.

## Exact request accounting

Add one public observation-only binder entry:

```python
project_request_view(
    *,
    canonical_messages: Sequence[ModelMessage],
    candidate_messages: Sequence[ModelMessage],
    params: ModelRequestParameters,
) -> RequestProjection
```

`canonical_messages` supplies original identities, content hashes, and exchange
provenance. `candidate_messages` is the sole message list rendered into the
projected request. Neither list is mutated. The binder reads its already
registered `note_provider` and takes an isolated `preview()`; the caller does not
pass a second provider or apply that preview.

`RequestProjection` is immutable and contains `tokens`, `total_tokens`, the
binding `change`, `resident_tokens`, `notice_tokens`, and `units`. `tokens` is
the exact planned sequence passed to `Session.plan`, including the assistant
prefix, and `total_tokens = len(tokens)`. The assistant prefix contributes to
the total but not to a history-unit span. Each
`RequestUnitSpan` has `unit_key`, `start`, `end`, `request_keys`, and an optional
`response_key`; offsets address `tokens`. A completed exchange uses its canonical
response `ds4.key` as `unit_key`. A newest request-only unit uses its first
canonical request key. For a view-only replacement, `ds4.view_of` supplies the
canonical identity. Resident preamble and notice costs are separate totals, not
anonymous units. The projection exposes no mutable planner state.

The implementation uses the existing `plan_transition()` path. The capability's
`RequestMeter` consumes this API and must not duplicate `MessageRenderer` or
planner logic. It reuses resident system/tools/instructions, sampled response
token records, request grouping, assistant prefixes, and notes. It must not
tokenize an approximation separately from `MessageBinder`.
`Session.plan(projection.tokens)` supplies the conformance-test transition kind
and cost; RollingWindow does not need a second public `plan()` API.

Do not cache request projections in this milestone. Recompute each candidate
through `plan_transition()` so hints, pending/restored notes, clock-derived
values, configuration, content, grouping, and frontier changes are reflected
without an invalidation list. A selection that fails or is abandoned publishes
no planner or live-state mutations. The binder's existing `project_request()`
remains the final exact fit check before a view is returned. `Session.ctx_used`
supplies the live reserve measurement. A later cache requires measurements
showing it is hot and one frozen input value object constructed from every
projection input; it must not use a hand-maintained set of cache-key fields.

Pi's provider-estimate calibration is not ported. Its accounting invariants are:
removed units remove their own cost, notice cost remains included, outgoing-only
content keeps its cost, and lower later costs never reopen a committed cut.

## Selection and cut semantics

Port the baseline selector's complete state machine:

1. Validate all original exchanges before applying a remembered cut.
2. Normalize restore-interrupted exchanges without losing outgoing-only
   alignment.
3. Group prefix units, completed turns, the protected active request, active
   exchanges, and trailing outgoing content.
4. Resolve a remembered frontier in raw canonical history and validated groups.
5. Keep the existing frozen notice and view until exact projected tokens exceed
   the effective budget. Equality, or a value between target and budget, does
   not advance.
6. Advance FIFO toward the effective target through prefix units, completed
   turns, then eligible active-turn exchanges.
7. Protect the active request and newest valid unread tool-result exchange.
   Interrupted exchanges do not gain unread-result protection.
8. Preserve keyed partial-turn remainders and later evict each completed
   remainder atomically.
9. If eviction ends at keyless content, snap back to the last safe keyed
   boundary. Never move backward past an already committed frontier.
10. On unusable provenance, use stateless FIFO toward the budget and report the
    baseline fallback reason without committing a frontier.

`token_budget` defaults to `128_000`; implicit `trim_to` is
`max(1, token_budget * 5 // 8)`. Effective budget is capped by the engine context
and the target scales with exact integer arithmetic. Explicit targets at or
above budget retain a stable cut but trim to the effective budget and produce
one warning per resolved pair per runtime process.

Selection errors retain the baseline codes: invalid settings/model context,
resident input too large, active request too large, and invalid message
structure. A failed selection commits no cut and leaves canonical history
untouched. Add `ContextSelectionError(EngineError)` with a structured `code`
field and the baseline diagnostic. Its `__str__` returns `[CODE] diagnostic`, so
the existing interactive and non-interactive exception printers cannot drop the
code. `AgentRuntime.run` is the before-request
error boundary: it records the failed run and `run_end`, then re-raises the same
exception. The interactive and non-interactive frontends render its structured
code and diagnostic through the normal `EngineError` path; neither matches on
message text nor converts the failure into a successful empty result.
A reserve failure raises `ContextExhausted` with the selection error as its
cause, preserving the code without changing the existing exception's public
shape. The tool fallback retains the exact text `Tool error: tool result still
does not fit`; it does not append a code to the model-visible result.

Protected-overflow first allows the full unread exchange above the normal
rolling budget when it fits the model context. If it cannot fit, replace
recoverable oversized results with exact read handles and paging results with
exclusion notices. Preserve live call/result pairing. Normal frozen-notice
behavior resumes without a fabricated frontier advance.

## Paging notice

The notice is a transient user request in the exact binder input view, after the
resident system prefix and before retained canonical messages. It has a
dedicated metadata marker and no canonical-history ownership. It is not inserted
into `ModelRequestContext` before harness normalization.

Port the current wording and behavior, including:

- no-summary explanation and recovery guidance;
- stable recent history and ordinary tool-result handles;
- every fully evicted user request and final public reply from the newest three
  evicted turns;
- no conversation contribution from prefix or partial-turn eviction;
- newest-first selection displayed oldest-first;
- 6,000 UTF-16-code-unit entry clips, 500-code-unit minimum useful clip, and
  `conversationCharacterLimit = min(32_000, floor(effective_budget_tokens * 0.4))`, then
  the smaller room left by the effective budget and protected floor. At four
  code units per estimated token, the second term is the baseline's
  10%-of-effective-budget conversation cap. `effective_budget_tokens` is the
  model-capped budget from selection, not the configured `token_budget`;
- exact `read_context_output` handles for clipped text;
- notice cost in both trigger and destination;
- frozen content between advances, with bounded resizing when a remembered
  notice no longer fits.

## Capability, fallback, and reserve recovery

Keep `ContextComposition.owner` as the single selection seam. It accepts an
existing custom `ContextStrategy` instance, a context-owner factory, or `None`.
The factory interface is
`Callable[[MessageBinder, LLMCompaction], ContextStrategy]`. Its RollingWindow
form is:

```python
ContextComposition.rolling(
    enabled=None,          # None resolves settings; a bool overrides them
    token_budget=None,     # positive int overrides settings
    trim_to=None,          # positive int or None for the adaptive default
)
```

`ContextComposition.rolling()` returns a composition whose factory constructs
`RollingWindow(binder, disabled_owner=compactor, ...)`. `build_agent_components`
constructs the concrete compactor first and invokes the factory once, so the
automatic disabled delegate and manual `/compact` service are the same object.
This factory is the sole supported RollingWindow composition path for the
default agent builder. Existing custom `ContextStrategy` instances retain their
current generic path, but a directly constructed RollingWindow is not a second
supported input path and the builder contains no RollingWindow-specific
instance adoption or owner/compactor reconciliation. There is no mutable
`set_disabled_owner()` method, ordering rule, or second strategy field.

The shared agent CLI parser used by the interactive TUI and `--non-interactive`
exposes `--context-strategy compaction|rolling`, `--context-token-budget`, and
`--context-trim-to`; it maps the Rolling name to `ContextComposition.rolling()`.
`raw` is not an agent path and gains none of these flags. The default is
`compaction`, preserving existing interactive and non-interactive behavior.

For CLI RollingWindow selection, resolve the strategy and effective token budget
before `open_engine`. Set `native_ctx = min(args.ctx, resolved_token_budget)` and
pass it as `open_engine(ctx=native_ctx)`. The existing worker then supplies that
value to `ds4_session_create` without a second allocation path. Reserve this
window whenever RollingWindow is selected, even if its initial enabled setting
is false, so later `/context-paging on` needs no native resize. On/off commands
change policy only; they never resize a live native session. A CLI preflight
settings failure emits its startup diagnostic and aborts before a session event
bus exists; programmatic runtime construction retains the status-then-raise
behavior below.

Programmatic callers choose the native context when creating their engine and
session. `AgentRuntime` cannot resize an existing native session; RollingWindow
clamps its policy budget to `session.ctx()` and documents the smaller native
allocation as a composition requirement, not a runtime promise.

`RollingWindow` is the one registered owner when selected. Its session state
holds the enabled override, frontier/frozen notice, restore-interrupted IDs,
navigator cache identity, latest input, and accounting state. Mutable session
data does not live in a per-run copy.

At composition, `build_agent_components` gives it the existing concrete
`LLMCompaction` as its disabled-state delegate:

- enabled: RollingWindow handles request selection, tool fit, and reserve
  recovery; automatic compaction does not run;
- disabled: the delegate handles those hooks with existing LLMCompaction
  behavior; recovery tools refuse execution;
- manual `/compact`: always calls the concrete compactor directly.

This preserves one owner and Pi's "off restores ordinary compaction" behavior
without registering two competing capabilities.

For view-only reserve recovery, advance the cut in the actual request-message
view, rebind through the existing retained reserve operations, and continue the
same `ModelResponse`. Do not append the view to canonical history. If no legal
cut can satisfy the reserve, raise `ContextExhausted`.

RollingWindow overrides the inherited pending-tool-fit path. It never calls
`_reject_until_fit` on canonical `ctx.messages`. Instead it builds the candidate
request view, runs the same selector, and verifies exact fit with
`project_request_view`. To reject an oversized trailing ordinary result, clone
its containing request with a fresh view-only `ds4.key`, set `ds4.view_of` to the
canonical request key, and change only the clone's part to `Tool error: tool
result still does not fit`. Repeat the baseline's minimal trailing-rejection
loop on view-only clones. If every allowed replacement still overflows, raise
`ContextExhausted`.

Add `ContextStrategy.request_messages(messages, run_context)` with an identity
default for ordinary model requests only. Keep
`ContextStrategy.reserve_messages(messages, run_context)` as the separate
reserve-recovery seam with its existing contract. In particular,
`LLMCompaction.request_messages` inherits the identity default, while its
unchanged `reserve_messages` override still selects `run_context.messages` when
a run context exists. Ordinary compaction requests therefore bind the
harness-normalized messages, never canonical history substituted through the
recovery hook.

RollingWindow's `before_model_request` leaves
`request_context.messages = ctx.messages` and stores the selected view in session
state. After the pinned harness finishes request normalization, and immediately
before `MessageBinder.prepare_model_request`, `DS4Model._open_stream` calls
`request_messages` and uses its returned view. RollingWindow overrides that
ordinary-request hook to return the exact stored view, including marked notices
and replacements. Its separate `reserve_messages` override returns the actual
request view only when `reserve_settlement._recover` performs reserve recovery.
The two hooks have separate call sites and contracts; neither delegates to the
other. RollingWindow's final selection measurement passes the selected candidate
`S` itself to `project_request_view`, and `request_messages` returns that same
message sequence with identical keys, parts, metadata, and order. It must not
rebuild a different candidate from the normalized canonical list after
selection.

This binder-side seam is required because harness merging preserves only its own
metadata namespace and an unbound marked request cannot later be split reliably.
No marked view-only message crosses that merge boundary. Projection and final
fit measure the same post-normalization binder input. Runtime adoption retains
canonical request history plus the new response and discards all marked view-only
request clones and notices. Save-record `request_view` serialization is the only
place those transient request messages persist.

## Lifecycle, settings, command, and status

`RollingWindowSettings` resolves `enabled`, `tokenBudget`, and `trimToTokens`
from the baseline `contextPaging` JSON object. Supported locations are:

1. trusted project `<project>/.ds4py/settings.json`;
2. global `<SessionStore.root>/settings.json` (the default root resolves
   `DS4PY_HOME`, then `~/.ds4py`);
3. programmatic RollingWindow constructor values, which are explicit ds4
   overrides and take highest precedence when supplied.

Following the explicit store root keeps tests and benchmarks isolated from the
developer's real global settings.

`AgentRuntime` and the shared interactive/non-interactive agent CLI parser gain a
`project_trusted` flag, exposed as `--trust-project-settings`. It defaults to
false. Project settings are ignored unless trusted; the flag grants no other
permission. Values accept only real booleans and integers satisfying
`1 <= value <= 2**53 - 1`, matching the baseline's positive-safe-integer bound.
Invalid project values fall through to global, then defaults. Direct policy
inputs raise instead of falling back.

Match the baseline failure behavior: a settings read/parse failure first
publishes `paging off` and emits a `context_paging_error` diagnostic, then
re-raises the settings error. Runtime/CLI startup aborts; it does not silently
continue with compaction. An enabled-state setting that was loaded successfully
never remains half-applied.

Install `/context-paging [on|off|status|stats]` only when RollingWindow is the
selected owner:

- no argument and `status` report state without resetting it;
- an actual `on`/`off` change resets cut and accounting and publishes status;
- repeated choices and `stats` preserve cut and accounting;
- invalid arguments return usage without state changes;
- `stats` is read-only and makes no native/provider call;
- command execution is idle-only under the existing registry admission rules.

`install_builtin_commands` inspects `runtime.model.context_owner`. When it is
RollingWindow, it registers a thin idle-only handler that calls
`runtime.context_paging(action)`; the runtime delegates to the capability. The
capability still has no TUI import.

Publish exactly `paging on` or `paging off` under the `context-paging` status
key. Clear it on every `session_end` (including `/new`, `/switch`, and close),
then publish the new state after successful session initialization. Trim-target
warnings use a separate `context_paging_warning` event with a `message` payload.
The TUI event subscription handles that kind alongside `agent_event` and renders
the warning. `run_noninteractive` subscribes through `runtime.on_event`, writes
`warning: <message>` to stderr, and unsubscribes in `finally`. Warning
deduplication remains capability-owned.

Lifecycle behavior:

- `/new` clears override, cut, accounting, navigation, and restore IDs;
- `/switch` clears override/accounting, classifies restored interruptions, and
  derives the cut from the request view bound in the save record;
- `forked` retains canonical keys but resets override/accounting and performs
  the same restore classification and bound-view cut derivation from the
  binder's current request view, preserving KV;
- every manual compaction attempt clears accounting when it starts; success
  resets the cut as well, while cancellation or failure preserves the cut. The
  enabled override survives every outcome;
- `model_changed`, if emitted by an embedding application, resets cut and
  accounting but preserves override and warning history;
- events and saved-entry notifications are idempotent so one transition cannot
  reset a newly established frontier twice.

No branch-navigation API is added. Future branch events can use the same
restore-classification seam.

## Save-record and restore contract

A paged native transcript can contain a transient notice or request-only tool
result replacements. The existing v1 assumption that every bound message exists
in the canonical snapshot is therefore insufficient.

Introduce save format v2 with an optional `request_view` field containing the
complete serialized model request view used to produce the KV payload. Serialize
it with Pydantic AI's model-message type adapter in JSON mode, preserving all
parts and metadata. Resident tool definitions and instructions are not
duplicated into this field: the existing current-preamble check decides whether
case 1 remains valid, and a changed preamble takes case 2.

The canonical complete snapshot remains unchanged and authoritative.
`request_view` is binding provenance, not a second history and never feeds
recovery or stats. V1 records omit the field and retain their current meaning.
V2 compaction saves may omit it; RollingWindow saves include it whenever the
bound view differs from canonical history.

Add read-only `MessageBinder.request_view() -> tuple[ModelMessage, ...]`. It
returns deep copies of the exact messages in the last successful bind, including
marked transient messages; mutating a returned copy cannot mutate binder state.
`records()` remains token provenance and is not a substitute. Saving calls this
accessor rather than rebuilding a candidate or reading `_bound_messages`.

Case-1 switch/fork binds the restored view through this same state, so a save
before any new request serializes the view that produced the loaded KV. Case 2
binds the fresh canonical render. With no bound request before the first model
call, the accessor returns an empty tuple and the save omits `request_view`.

Unchanged view messages retain their canonical `ds4.key`. Every synthetic or
content-replaced view message receives a fresh view-only `ds4.key` plus:

- `metadata['ds4.context_paging']`, identifying `notice` or `recovery`;
- `metadata['ds4.view_of']` for a replacement, naming its canonical message key.

This prevents `MessageBinder.adopt()` from replacing canonical content with a
recovery substitution. Notices have no `view_of`. Canonical cut identities never
use these synthetic view keys.

Save order remains KV -> complete canonical snapshot -> save record. Saving a
RollingWindow session writes:

- the full canonical `_messages` snapshot, including paged-out content;
- `request_view`, including transient notices/replacements when present;
- token segments and hashes for exactly that request view.

Select the restore case before provenance validation. `AgentRuntime.switch`
first loads the record and canonical snapshot structurally, then checks payload,
preamble, and whether the selected owner enables exact request-view restore. It must
not call `validate_restore_snapshot(snapshot.messages, record.segments)` before
that choice: view-scoped segment keys need not exist in canonical history.

For eligible case 1, validate `request_view` plus `record.segments`, bind them
to the payload, then adopt the full canonical snapshot independently in the
runtime. `binding_provenance.prepare_request_view_provenance()` owns this
validation and returns the bound view plus its validated view-to-canonical
mapping. It reuses the module's canonical part validator, content hash, key
handling, and `prepare_provenance()` segment checks. `store.SegmentProvenance`
remains the persisted segment record. `context_paging.history` consumes the
validated mapping to derive and replay the cut frontier; it does not reimplement
key, hash, marker, or segment validation.

Validate the canonical snapshot's own schema, media, and stable keys
independently rather than against view-scoped segments. Every keyed segment
must resolve exactly once in `request_view` with a matching content hash. Every
unmarked view message must also occur in the canonical snapshot with the same
key/hash; every view-only key must carry a valid paging marker and, for a
replacement, an existing `view_of` target. The canonical snapshot may contain
arbitrary additional paged-out messages. The view need not contain every
canonical message.

For case 2, ignore `request_view` and its segments, validate only the canonical
snapshot's structure/media/keys, and fresh-render full canonical history. When
`request_view` is present, also ignore `record.segments` for notes: do not call
`notes.restore_from_segments` or `binder.restore_notes` with view-scoped data.
Reset note and restored-note state so the canonical render can emit the correct
first-turn date and hints. Unpaged records without `request_view` retain the
existing canonical segment note restoration. Case 1 continues to restore notes
from its validated view segments.

Case 2 applies to `/strip`, payload or preamble mismatch, disabled RollingWindow,
and non-Rolling owners. Malformed view provenance matters only for eligible
case 1; any required validation failure occurs before live state changes. The
`StoreError` names the session directory, record run/step, and the missing or
mismatched view key, canonical target, or snapshot as applicable.

RollingWindow reconstructs a structured frontier from the canonical/view gap,
not from the first retained canonical message. Ignore the synthetic notice and
map replacements through `ds4.view_of`, then derive:

- no omitted content: an empty frontier;
- only whole turns omitted: a `wholeTurn` frontier at the last omitted response
  `ds4.key`;
- part of an active turn omitted: a `partialTurn` frontier containing the
  retained user request's `userHistoryId`, the last omitted response `ds4.key`,
  and the optional omitted `tool_call_id` anchor. The retained user request may
  be the first canonical message in the view.

Replaying that frontier over canonical history must reproduce exactly the
view's retained canonical messages and per-turn exchanges. A mismatch is invalid
view provenance and fails case-1 restore atomically before live state changes.
Fork derivation uses the same algorithm against the binder's current view and
current canonical history, including an active remainder that has since
completed. The loaded notice is retained and no separate frontier is persisted.

The first follow-up extends the loaded KV. A valid view with omitted canonical
messages must contain its paging marker. With no `request_view` (v1), a full
equal view, a fork before the first request, or a post-compaction reset, start
with an empty frontier and let the next exact budget check decide whether a cut
is needed. This preserves a full loaded view without an unnecessary prefill.

Case 1 binds `request_view` only when the selected owner is an enabled
RollingWindow. A disabled RollingWindow, LLMCompaction, and every other owner
take case 2 and fresh-render full canonical history. In particular, the disabled
delegate never receives a paging notice or view-only replacement as compaction
history.

Image-conditioned sessions save payload-less (`payload_bytes=0`, no KV) and
replay through the multimodal path. Request-view serialization adds no
image-storage exception.

## Recovery tools and wire protocol

Implement the baseline tool names and strict schemas exactly:

- `search_history(query, files?, tools?, failed?, limit=5, load=false)`;
- `browse_history(historyId?, sequence?, direction, count=5, stride=1)`;
- `load_history(historyIds[1..3])`;
- `read_context_output(historyId, source?, part?, mode?, contentIndex?,
  toolCallId?, offset?, limit?)`.

Keep the baseline maxima, defaults, optional-selector rules, camelCase JSON,
stable references, previews, filters, errors, and result ordering. Public DTOs
use the baseline paths and field names rather than exposing Pydantic's internal
serialization layout.

The complete serialized text reply is at most 16,384 UTF-8 bytes. Part
descriptions are at most 4,096 bytes. Load at most three items, smallest first
for fitting while retaining requested output order. Large items defer to bounded
part descriptions and read handles; one large item cannot block a smaller one.
Items containing images always defer regardless of byte size, so `load_history`
returns their part descriptions and handles rather than inlining the item.

`read_context_output` retains:

- `text`, `parts`, and `image` modes in the public schema;
- legacy `assistant` and `toolResult` selectors with unique-choice defaults;
- public JSON Pointer handles and bounded choice/error lists;
- a JSON header block followed by an unescaped page block;
- `text` pages for strings/plain text blocks and exact JSON for other values;
- offsets and limits in UTF-16 code units, independent of Python string indices;
- continuation arguments and no split surrogate pairs;
- a real `BinaryImage` for a valid explicit image-mode request on a vision
  engine, and the explicit M5 error on a non-vision engine.

Use an explicit UTF-16 codec/index adapter; Python code-point slicing is not a
compatible substitute. Serialize replies through one byte-budget function that
counts content, metadata, escaping, and continuation fields. Do not duplicate
payloads into a `details` field.

Pydantic adaptation returns model-visible text blocks. Text serialization
exposes only image metadata and handles. Binary data never enters JSON,
previews, search, or ordinary text reads. Image mode returns a real `BinaryImage`
on a vision engine and the explicit M5 error on a non-vision engine, never a
partial or text-encoded attachment.

All four tools refuse with `Context paging recovery tools are disabled.` while
paging is off. They read canonical history at execution time and invalidate the
navigator only when visible stable IDs change.

## Statistics

Preserve the baseline report sections and unavailable/zero semantics.

- **Stored size:** total physical bytes of regular files under the live
  session's `steps/` directory, excluding each run's `events.jsonl` telemetry.
  Include `run.json`, `snapshot-keys.jsonl`, snapshots, tool-effect records, and
  externalized media. Count each content-addressed media file once. KV, save
  records, and events are excluded because Pi's corresponding value measures
  history storage, not KV or telemetry.
- **History tokens:** an explicitly estimated (`~`) whole-session value over all
  saved runs/snapshots, deduplicating repeated snapshots by stable message key
  and content hash. Distinct revisions and summaries remain distinct. Port the
  baseline's pure estimate: sum UTF-16 code units and ceiling-divide by four;
  count user/text/tool-result content, thinking, and tool name plus JSON
  arguments; use 4,800 units per image. Load every snapshot through
  `FileStepStore`'s media-aware read path and rehydrate externalized text with
  its public media restoration API before hashing or estimating. Do not parse
  raw snapshot JSON and mistake media references for content. Deduplicate after
  rehydration by stable message key and content hash. Exclude the resident
  system/tools/instruction prefix and the transient paging notice, matching Pi's
  saved-history boundary; exact request input statistics account for that prefix
  separately. Share `text_units.py` and `estimates.py` with notice construction
  rather than duplicating UTF-16 or image-estimate rules. This estimate runs
  without an engine, is for display only, and never enters selection.
- **Input tokens:** latest exact `RequestProjection.total_tokens` for the live
  selection. RollingWindow also records that value as a validated non-negative
  safe integer in the final canonical response's
  `metadata['ds4.paging_input_tokens']`, so restore does not confuse
  aggregate work counters with one selected request total. For an older saved
  response proven to represent one request sync, reconstruct the total as
  `usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens`:
  `DS4StreamedResponse` assigns prefilled input and cached reads separately.
  Require all three counters and `metadata['ds4.request_sync_count'] == 1`, a
  new response-provenance field stamped by `DS4StreamedResponse`. A count above
  one identifies reserve/recovery work; use the separate exact metadata rather
  than aggregate usage. An old or damaged record without exact metadata or an
  explicit single-sync count reports `unavailable`, never a falsely exact value.
  One `read_request_input()` adapter returns an immutable
  `InputTokenReading(provenance, tokens)`, where `provenance` is `exact`,
  `reconstructible`, or `unavailable`; report code consumes that typed result and
  never re-derives the sync-count rule. Output is excluded. Mark only estimated
  fallback values with `~`.
- **Paging budget/model window:** effective values and current percentage;
  disabled shows `inactive`.
- **Cache totals:** sum `cacheRead` and `cacheWrite` once per stable saved
  response/tool usage record across all runs. Any missing/invalid required
  counter makes that total unavailable; explicit measured zero remains zero.

Reading snapshots must tolerate the step store's documented damaged-file
behavior. `collect_statistics()` receives an explicit `StatisticsStore` provider
and session directory; it never reaches through `AgentRuntime`. The runtime's
existing command adapter supplies the current `FileStepStore` and directory, so
adding statistics requires no further runtime persistence or store logic. Stats
does not mutate navigation, cut state, accounting, settings, status, native
state, or canonical history.

## Verification and parity evidence

### Differential contract fixtures

Add `scripts/generate_context_paging_fixtures.mjs` as a committed, manually run
generator. It accepts the baseline checkout path, verifies commit `4409e5e`, and
uses that checkout's own Node dependencies. It needs no ds4 `package.json`,
Python, runtime, or CI dependency. Commit selected language-neutral expected
JSON under `tests/fixtures/context_paging/` with a manifest naming the baseline
and generator command. The generator is reproducibility tooling, not a second
test runner or a production dependency.

Cover:

- settings precedence and integer boundaries, including `2**53 - 1` accepted
  and `2**53` rejected;
- exchange projection and public privacy/exclusion shapes, including newest
  normal incomplete omission, older incomplete failure, live abort/error
  normalization, denied and retry failures, and normal length-capped responses;
- stable, partial, keyless, fallback, and protected selection frontiers using
  injected additive token costs;
- notice conversation selection, clipping, handles, and the low-budget 10%
  conversation cap, including configured budget above the native/model window;
- search/browse/load ordering and filters;
- reply byte limits, deferred parts, UTF-16 pages, selectors, image metadata,
  unconditional image-item load deferral, and `BinaryImage` image recovery
  (explicit error on non-vision engines).

Where Pi estimates and ds4 exact rendering cannot share numeric inputs, compare
structure and decisions, then pin ds4's exact totals separately against
`FakeNative`.

### ds4 integration and regression tests

Use real capabilities and `FakeNative` to prove:

- full history remains canonical while request views page;
- exact budget/notice counts and stable KV prefixes between cuts, including
  fresh projection results across hints on/off, restored-note changes, and
  clock-derived note changes without a projection cache;
- case-2 restore with the first turn paged out re-renders saved date/hints notes
  from canonical history instead of restoring view-scoped note state;
- `Session.plan(projection.tokens)`, including the assistant prefix and
  `total_tokens = len(tokens)`, matches the following `Synced` plan;
- cut restore/rebuild costs match the following sync plan, with `/switch` and
  fork fixtures for an active partial turn and its later completed remainder
  asserting identical retained messages and extension of loaded KV;
- saving immediately after switch/fork and before a new request reads the exact
  bound view from `MessageBinder.request_view()` and matches the loaded KV;
- tool overflow and mid-response reserve recovery continue correctly, including
  byte-for-byte unchanged canonical `ctx.messages` after a rejected tool result;
- disabled fallback uses LLMCompaction and manual compaction remains available;
- startup defaults to compaction, while CLI RollingWindow selection passes
  `min(args.ctx, token_budget)` to native session creation;
- paging calls/results, thinking, signatures, and nested paging-only wrappers
  never leak through recovery; mixed, malformed, and absent per-result wrappers
  preserve ordinary public output;
- restored incomplete exchanges page safely while malformed live exchanges fail;
- `/new`, `/switch`, fork, compaction, and repeated events follow lifecycle
  rules without losing keys or duplicating resets, including accounting on
  manual-compaction start, cancellation, and success;
- settings file I/O honors project trust, explicit store-root isolation, and
  programmatic precedence; read/parse failures publish `paging off` when a
  session exists, emit their diagnostic, and abort startup;
- trim-target warning deduplication survives `/new` and `model_changed` as
  specified, warnings reach both frontends, selection failures preserve their
  code without becoming successful empty results, and `session_end` clears
  status before the next successful initialization publishes it;
- v1 records still restore, v2 records preserve full history plus exact view,
  bad view provenance is atomic, and notice/replacement saves reach case 1;
  missing-payload (strip-equivalent), disabled-Rolling, and non-Rolling restores
  validate canonical history independently and take case 2 without feeding
  transient messages to compaction;
- all conformance items 1–9 pass, with RollingWindow satisfying items 1–5;
- command/status/stats behavior and disabled tool refusal, including a real
  `FileStepStore` snapshot with externalized text, its documented damaged
  snapshot behavior, and exclusion of resident system/instruction parts;
- input statistics cover cached append, exact restore, and reserve recovery,
  while missing old counters or ambiguous multi-sync usage is `unavailable`;
- no prefill on exact view restore and no notice leakage into canonical history;
- with a retained user request first and with a resident system request first,
  post-normalization binder input preserves notice/replacement keys and markers
  and canonical history remains unchanged;
- canonical, harness-normalized, and Rolling-selected messages are observably
  different in one regression fixture: LLMCompaction's ordinary request binds
  the normalized messages while its recovery hook still selects canonical
  history, and RollingWindow binds the same selected candidate view passed to
  `project_request_view`, with identical keys, parts, metadata, and order, not
  the normalized canonical list.

Run focused RED/GREEN cycles, then:

```bash
uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
uv run --frozen --extra agent pytest -m "not build and not live" -q
```

The M4 live criterion remains a long RollingWindow session within budget. Do not
claim native/live parity from portable tests.

## Builder choices

The builder may choose private helper names, concrete dataclass layouts, async
filesystem offload, and the smallest Pydantic `ToolReturn` adapter that preserves
the wire contract. These choices must not alter the public behavior, ownership
boundaries, save format, no-projection-cache decision, or verification
requirements above.
