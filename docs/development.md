# Development guide

This guide covers environment setup, portable tests, native library checks, and live replay parity.
Run the commands from the root of a ds4-py checkout.
Check out the revision that you want to test before you start.

## Enter the development environment

Follow [devenv's installation guide](https://devenv.sh/getting-started/) to install Nix and devenv.
On macOS, use the recommended Nix installer:

```bash
curl -sSfL https://artifacts.nixos.org/nix-installer | sh -s -- install
```

Devenv recommends this installer because it can handle OS upgrades and has better support for Apple silicon.
From the ds4-py checkout, enter the project environment:

```bash
devenv shell
```

The environment provides Python, `uv`, a C compiler, GNU Make, Git, curl, GNU coreutils, unzip, and actionlint.
`devenv.lock` pins the Nix inputs.
`uv` uses the Nix Python and does not download another interpreter.
It stores the project's virtual environment in `.devenv/state/venv`.
Shell startup does not install the Python dependencies.
Run all remaining commands inside this environment.

For automatic activation, install direnv and enable its hook in your shell.
Then run `direnv allow` in this checkout.
The included `.envrc` loads devenv.

## Run portable tests

Install the Python dependencies and run the portable tests:

```bash
uv sync --frozen --extra agent
uv run --frozen --extra agent pytest -m "not build and not live" -q
```

The above `pytest` run needs no ds4 source tree, native library, or model.
It tests the Python code and synthetic native contracts.
It does not prove that model inference works on your hardware.

Install the prek hook once, then run the same static quality gate used by CI:

```bash
uv run prek install
uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
```

The gate includes Ruff lint and formatting, ty, TOML, YAML, JSON, GitHub workflow schema checks, actionlint, and general file hygiene.
Run ty directly when you need its complete diagnostics without the other hooks:

```bash
uv run --frozen --extra agent ty check
```

Use `TypeIs`, not `TypeGuard`, for custom narrowing validators.
Prefer precise types, generics, and `object`; keep `Any` only at reviewed dynamic boundaries.
See [`AGENTS.md`](../AGENTS.md) for the complete typing and lint policy.

When you change packaging or CI configuration, run the relevant checks:

```bash
uv build --wheel
unzip -l dist/*.whl
actionlint .github/workflows/ci.yml
```

## Pax native acceptance

The portable suite excludes live model tests. The opt-in Pax live tests use a
disposable workspace. One starts `ds4py --ui pax --non-interactive`, performs
real `write_file` and `read_file` calls, and checks the native KV payload and
persisted tool round trip. The other uses a real PTY to exercise `/context`,
`/usage`, `/engine`, `/plugins reload ds4`, post-reload generation, KV reuse,
and terminal persistence. They trust only that disposable workspace.

Build or select a native library with its sibling `libds4.abi.json`, then run:

```bash
mkdir -p /tmp/ds4-pax-native
DS4_LIB=/absolute/path/libds4.so \
DS4_TEST_MODEL=/absolute/path/Qwen3.8-27B-Q4_K_M.gguf \
DS4_TEST_CTX=32768 \
DS4_TEST_TOKENS=1024 \
DS4_TEST_TIMEOUT=900 \
uv run --frozen --extra agent pytest -q -rs tests/live/test_pax_native.py \
  --basetemp=/tmp/ds4-pax-native/qwen
```

For a Bonsai regression, change `DS4_TEST_MODEL` and the `--basetemp` path and
set `DS4_TEST_CTX=16384`. The tests read the backend from the manifest. The
headless test writes `pax.stdout` and `pax.stderr`; the PTY test retains
`pax-native-pty.raw`. Both retain model outputs, native events, and save
artifacts. Coordinate GPU access before running them. These are native
acceptance checks, not inference-quality benchmarks. The maintained portable
PTY suite uses a fake native engine separately.

`bench/pax_native_acceptance.py compaction-cancel` and
`bench/pax_native_acceptance.py reserve` cover the direct runtime compaction,
cancellation, and response-reserve gates. Pass the normal ds4 model, library,
backend, context, token, temperature, and seed options. Each scenario starts a
new session, so use a separate empty `DS4PY_HOME` for each run. `reserve` seeds
its own compacted history, then adds recent turns that reserve compaction can
drop; it does not run the compaction/cancellation scenario first. Its reply must
outlast the room left for it and still fit the turn budget, so reserve runs use
`--tokens 2048`. The acceptance report records the exact commands used.

## Model tool-call formats

ds4-py owns the tool-call format for each model family: DSML, GLM, Qwen, and Hermes. Each format includes a parser in `src/ds4py/engine/tool_syntax/`, a tool prompt block, and history rendering. These parts depend on the chat template and token transcript that ds4-py already drives. Downstream agents set model policy, such as sampling and decode controls, but do not ship tool-call parsers.

Mellum uses the Hermes tool-call format.

`make_parser` selects a parser from the native `EngineInfo` fields. It checks `is_mellum` before `is_qwen4`, because Mellum also reports `is_qwen4`. To add a format, add its parser beside the others and select it in `make_parser`. Implement its tool prompt and history rendering, and add fixtures from the reference implementation.

## Context compaction

The default agent registers `LLMCompaction` as its automatic context owner.
Before a model request, it checks the bound transcript against the configured
context size. The default soft trigger is 85 percent (`used >= int(ctx * 0.85)`).
It also triggers when free space is no greater than the larger of
`min(8192, ctx // 8)` and `summary_reserve() + 128`. The summary reserve includes
the rendered reason-bearing summary suffix, 64 safety tokens, and a summary
budget of `max(256, min(ctx // 8, 4096))` tokens (1024→256, 8192→1024,
65536→4096).

Trigger sizing and private summary execution share `summary_budget` and exact
`summary_suffix` rendering, not policy. The conservative trigger appends
`Compaction reason: context pressure before continuing the current task` to its
reserve prompt and retains the +64 safety and +128 threshold margins. Execution
uses the fixed, reason-free summary prompt against the caller's exact token
prefix, followed by the no-think assistant opener. It leaves one spare native
slot, rejects fewer than 256 remaining output slots, and caps output at
`min(remaining_room, summary_budget(ctx))`. The trigger reserve is intentionally
not the private generation request; no reason is passed to summary jobs.

The same owner receives oversized tool-result hooks and response-reserve
requests. When a response reaches its reserve boundary, generation pauses,
compaction attempts to make room, and generation resumes in the same
`ModelResponse`. Already delivered response text is not emitted again. Summary
tokens count once as output usage for automatic compaction, but never become
response text. Threshold, tool-overflow, and reserve recovery count successfully
emitted `SummaryToken` output even if the owner subsequently fails or is
cancelled. On success, only the unobserved remainder of
`RoomResult.generated_tokens` is added, so emitted summary output is never
charged twice; a failure before emission adds nothing.
Custom owners that emit no summary events retain their result-based accounting.
If the owner reports failure, at least the trailing tool result becomes a tool
error even if the owner reduced history enough to fit. Grouped results reject
only as many trailing results as necessary, with an exact fit check even when
the owner reported success. If reserve recovery cannot
make room, the response fails with `ContextExhausted`.

### Manual compaction and custom owners

In the interactive shell, `/compact` takes no arguments. It reports the token
change on success or `Nothing to compact` when there is no removable history.
It is rejected while a run is active, including while an interactive tool is
waiting for an answer; it neither queues compaction nor treats the command as
the answer. The programmatic entry point is `await runtime.compact()`, with the
same idle-only restriction.

`ContextComposition(owner=custom_strategy)` replaces the default automatic
owner with a `ContextStrategy` capability. Exactly one automatic owner is
registered: the selected capability receives the tool-overflow and
response-reserve hooks as well as model-request hooks. The selection survives
`/new` and `/switch`.

`runtime.components.compactor` remains a concrete `LLMCompaction` manual
service, even when a custom automatic owner is selected. Its
`compact_messages(messages, reason="manual")` method operates on the supplied
history in place. The runtime's manual entry point uses this service, not the
custom owner. Replacing the automatic owner does not register a second
automatic compactor. Use the runtime entry point for its operation guard.

Summary preparation and native replacement run off the event loop through
retained, shielded executor operations; all native calls still go through the
single engine worker. Provenance preparation and binder/message publication
stay on the loop. Session listeners (including manual-compaction progress) run
on that same loop. The TUI keeps one input application running while an async
slash command executes, so the compacting footer actually paints, Ctrl-C can
signal the operation, and registry-marked immediate commands still busy-reject.
Other input retains the existing queue/answer routing; cancelling the command
does not cancel the input loop or create a competing prompt.

One compaction attempt owns its entire drain. Overlapping attempts reject
before emitting progress. While a runtime manual compaction is active,
run/compact/save/new/switch/fork reject immediately rather than queue or cancel
it. `runtime.cancel()` signals that operation; `runtime.close()` cancels and
rejects new operations from the start of closing and awaits its drain before
closing session state. Concurrent closes share that teardown boundary. A
cancelled close retains its run-drain waiter and finishes teardown before it
re-raises cancellation or releases other close waiters.
Cancellation, including repeated `Task.cancel()` or AnyIO deadlines, never
abandons the executor work. A native replacement that already succeeded
publishes its matching prepared Python
state before cancellation propagates; a failed replacement publishes nothing.
The terminal event follows drain/publication and still reports cancellation,
not a fabricated successful compaction.

Nonstream reserve recovery uses the private `get_current_run_context` accessor
from the exactly pinned harness to select canonical history. This is the
nonstream equivalent of `request_stream`'s explicit context, not another history
store: a request-only copy cannot preserve a commit followed by an owner error.
No custom-owner method signature or dependency version changes are required.

### Reserve owner operations and legacy compatibility

`ContextRequest.operations` is optional and defaults to `None`, preserving
existing positional requests and `make_room` signatures. Owners opt in with
`reserve_operations = True`; built-in `LLMCompaction` does so. During reserve
recovery they use `request.operations.prepare_summary(bottom)` and
`replace_transcript(replacement, reason=...)`, or the corresponding retained
`prepare_summary_async` / `replace_transcript_async` methods. Async methods
validate the selected task on its owning loop **before** executor submission;
do not use naked `asyncio.to_thread(handle.method, ...)` in strict mode.
Threshold/manual idle compaction continues without a handle.

`LLMCompaction` subclasses inherit `reserve_operations = True`; inheriting the
built-in is itself an opt-in. Subclasses overriding `make_room` with raw Session
calls must migrate to `request.operations`, or explicitly set
`reserve_operations = False` to retain the legacy adapter and its limitations.

For custom retained executors that must publish a successful native result even
on cancellation, `operations.issue_authority("summary")` or
`operations.issue_authority("replacement")` is the public loop-side ticket
factory. Issue before executor submission and pass the
result to the matching Session `authority=` keyword. Prefer the handle's normal
methods otherwise. The ticket cannot be consumed by listeners, even when
deliberately supplied; listener denial leaves it usable by the selected owner.

Strict windows deny raw Session native operations even for the owner. Each
handle call issues a session/window/operation-bound, one-shot execution ticket,
consumed under the Session lock. Children and listeners cannot issue tickets.
Exit, reserve decisions and close revoke unused tickets; a stale window cannot
revoke a newer one. Cancellation drains native work and publishes committed
Python provenance before window revocation, decision and round reconciliation.
These handles do not authorize ordinary append/truncate/checkpoint mutations.

Unchanged custom owners default to the localized legacy adapter in
`engine.reserve`: direct Session calls and naked `asyncio.to_thread` retain their
behavior. Its `legacy_reserve_authority` ContextVar cannot distinguish owner and
child executors (both inherit the same context). This is compatibility, **not
security isolation**. There is no claim of total ContextVar removal. Generic
lifecycle delivery retains only its `in_session_listener` reentrancy marker and
same-loop nesting; it no longer copies or clears reserve-specific authority.

### Compaction session events

Every started attempt emits `before_compact(reason, old_tokens)` before tail
planning, then exactly one `compaction_finished(reason, outcome)` in `finally`.
The terminal outcome is `compacted`, `noop`, `failed`, or `cancelled`. A busy
rejection starts no attempt and emits neither event.

Only a successful commit emits `compacted(reason, old_tokens, new_tokens,
generated_tokens)`, before `compaction_finished`. No-op, failure, and
cancellation never fabricate success or reset the system-note provider. An
internal error after native replacement also terminates with `failed`; this
notification does not promise rollback of a replacement that already succeeded.

The footer restores its previous idle/running status from the terminal event,
not a command name or a success notification. A later `run_end` takes precedence
so a late finish cannot revive a completed run. All three displayed success
counts must be non-negative integers (not booleans); the footer validates the
complete count payload and terminal outcome before mutating their state.

### History replacement and persistence

Summary generation uses the session's model with thinking disabled and greedy,
tool-masked decoding. The engine receives only the selected token prefix; the
capability selects the message tail. The tail budget is
`max(1, min(ctx // 10, 50_000))` tokens, adjusted to whole messages and complete
tool exchanges. Retained token IDs are copied from the transcript, not
reconstructed from message text, including an open response tail during reserve
recovery.

Compaction replaces the live canonical message list in place with one summary
request followed by the retained messages. It preserves system instructions,
assigns a fresh `ds4.key` to the summary request, and preserves the retained
messages' stable keys and token provenance. The native transcript becomes the
system prefix, rendered summary request, and verbatim retained tail. It is not
an extra summary appended to otherwise unchanged history.

The commit prepares message provenance first, performs native replacement as
the only fallible mutation, then installs the prepared binder and message
state. A failed native replacement leaves the previous history and transcript
intact. An interrupted or failed replacement sync restores the prior native
prefix, preserving any not-yet-evaluated transcript suffix, without emitting
another usage-accounting sync. Restoration must complete successfully; an
exception or interrupted restoration poisons the worker, retaining the original
replacement failure as exception context, so mismatched state cannot be reused.
Checkpoint disposal is also part of replacement before Python publication. A
disposal failure restores prior native tokens and poisons the worker even when
restoration succeeds, because checkpoint resources may already be removed.
There is no Python-history rollback protocol. Summary preparation restores the
borrowed native state before replacement. A summary restoration failure is
surfaced and poisons the worker rather than continuing with private summary
state.

Saving writes the compacted current history and matching native payload.
Switch and fork preserve its keys and provenance. Existing step snapshots
retain the removed messages, so compaction is not a deletion or redaction of
older run records. Save-record v1 remains readable; v2 adds an optional exact
RollingWindow request view. Old step snapshot formats are unchanged.
An exact compatible native KV payload is reused with no restore prefill; the
next request extends the loaded state. With an absent, stripped, or
incompatible payload, the compacted messages are rendered again and the next
request performs a rebuild prefill.

### Verification limits

Portable agent, engine, persistence, and conformance tests use synthetic native
contracts, including FakeNative. They do not establish native inference or live
replay parity; full native inference and live replay parity remain deferred.
The live setup below describes how to collect that separate evidence, not a
completed compaction parity result.

Two scope gaps remain:

- There is no command-level `/strip`. Existing payload removal and restore
  paths cover the equivalent stripped-payload behavior in portable tests.
- C's second nearly-full restored-context `summary_bottom` cutoff and its
  retained-unsummarized-token path are not implemented. When no history can
  safely be removed, compaction is a no-op; when summary generation cannot fit,
  it fails with prior state preserved instead of implementing that C fallback.

The trigger rules and covered continuation behavior do not imply complete C
parity. Other deferred milestone work is not made complete by compaction.

## Rolling context paging

`RollingWindow` is a view-only alternative to automatic compaction. It keeps
canonical history intact and selects a bounded request view. Older exchanges
remain available through the `search_history`, `browse_history`, `load_history`,
and `read_context_output` tools. Portable tests cover this policy with
`FakeNative`; they do not prove native inference or live replay parity.

The shared agent CLI uses compaction by default. Select rolling paging with:

```bash
uv run ds4py agent --context-strategy rolling \
  --context-token-budget 100000 --context-trim-to 62500
```

`--context-token-budget` and `--context-trim-to` accept positive integers.
Rolling selection opens the native session with `ctx=min(--ctx, token_budget)`,
even when paging starts disabled. This reserves the smaller native window so a
later enable needs no native resize. On/off commands never resize a live
session. The raw engine CLI does not have these agent flags.

### Settings and project trust

The `contextPaging` JSON object supports `enabled`, `tokenBudget`, and
`trimToTokens`. Settings resolve in this order, with later sources taking
precedence:

1. trusted project `.ds4py/settings.json`;
2. global `<SessionStore.root>/settings.json` (`DS4PY_HOME`, then `~/.ds4py`);
3. explicit `RollingWindow` constructor values.

Project settings are ignored by default. Pass `--trust-project-settings`, or
`project_trusted=True` to `AgentRuntime`, to read them. This flag grants no
other permission. Invalid file values fall through to the next source; invalid
direct values raise. A file read or JSON parse error emits a paging diagnostic
and aborts startup instead of silently selecting compaction.

Programmatic composition uses `ContextComposition.rolling(...)`. This is the
supported path for combining RollingWindow with the default agent builder. A
programmatic caller must allocate a suitably sized native `Session` itself;
only the shared CLI applies the automatic `ctx` clamp. When paging is disabled,
the owner delegates tool overflow and reserve recovery to `LLMCompaction`.

### Commands, status, and lifecycle

A RollingWindow runtime registers `/context-paging [on|off|status|stats]`. No argument
and `status` report `paging on` or `paging off`. Repeating the current choice,
requesting status, and invalid usage do not reset the cut or accounting. An
actual on/off change resets both and publishes the new status. Commands are
idle-only.

The footer status key is `context-paging`. Every `session_end` clears it, and a
successful new or restored session publishes its current state. Trim-target
warnings use `context_paging_warning`; the TUI displays them and noninteractive
runs write `warning: <message>` to stderr. Warning deduplication lasts for the
runtime process.

`/new`, `/switch`, and fork reset session-scoped overrides and accounting.
Manual compaction clears accounting when it starts; only a successful commit
resets the rolling cut. Cancellation and failure preserve the cut. A
`model_changed` event resets cut and accounting but preserves the enabled
override and warning history.

Saving a RollingWindow session writes full canonical snapshots and, when
available, the exact bound request view in save-record v2. A compatible restore
binds that view without prefill and derives its frontier from validated
provenance. The next selection rebuilds the transient notice and its tool
recovery reference from evicted canonical history; a stable retained view then
extends the loaded KV. A disabled owner, legacy record, missing payload, or
incompatible preamble fresh-renders full canonical history without feeding
transient paging messages to compaction.

### Statistics and request-input provenance

`/context-paging stats` reports stored history size, estimated whole-session
history tokens, latest request input, the effective paging budget and model
window, and whole-session cache totals. Stored size covers regular files under
`steps/`, including content-addressed media once, but excludes `events.jsonl`,
KV payloads, and save records. Snapshot reads use `FileStepStore`'s media-aware
`list_snapshots` API, so externalized text is restored before hashing and
counting; the store's documented damaged-snapshot skipping is preserved.
Repeated snapshots deduplicate messages by stable key and content hash.

History tokens are display estimates marked with `~`. Input and cache counters
are not estimates. RollingWindow stamps exact selected input as
`ds4.paging_input_tokens` on the final canonical response, and every response
records its observed `ds4.request_sync_count`. An older response without exact
input is reconstructible only when that count is one and input, cache-read, and
cache-write counters are all present. Ambiguous or damaged records show
`unavailable`. Explicit zero cache counters remain zero; a missing or invalid
required counter makes only the affected total unavailable. Statistics use the
current store explicitly and do not call the model or native engine or mutate
canonical history, cuts, navigation, accounting, settings, or status.

## Choose a backend

The backend is the compute implementation that runs model inference.
Use the same backend for `libds4`, `ds4-agent`, trace capture, and replay.
Pass the backend explicitly because the build defaults to Metal on macOS and CPU on other systems.

| `BACKEND` value | Choose this backend when | Extra requirements |
| --- | --- | --- |
| `cpu` | You want a CPU baseline or have no supported GPU. | None beyond the development environment. |
| `metal` | Your Mac supports Metal. | macOS, the macOS SDK, and Apple Command Line Tools. |
| `cuda` | Your machine has a supported NVIDIA GPU. | The CUDA toolkit and its `nvcc` compiler. |

`ds4py build` does not support ROCm yet.
Set `BACKEND` to one value from the table:

```bash
export BACKEND=cpu  # Change this to metal or cuda when appropriate.
```

For Metal, `devenv.nix` selects Apple SDK 15 for the pinned ds4 source's macOS 15 Metal APIs.
It also sets `MACOSX_DEPLOYMENT_TARGET` to `15.0`.
These settings avoid the deployment-target conflict between devenv's default SDK and PyTorch on macOS.

For CUDA, set the GPU architecture before the native builds:

```bash
export CUDA_ARCH=native
```

The `native` value targets the local NVIDIA GPU.
Replace it with an explicit value such as `sm_86` when your setup requires one.

## Get the matching ds4 source

Build `libds4` and `ds4-agent` from the same ds4 source revision.
These commands read the upstream repository and commit from [`src/ds4py/abi/pins.py`](../src/ds4py/abi/pins.py).
Do not substitute the current ds4 `main` branch.

```bash
export DS4_SRC="$PWD/../ds4-src"
read -r DS4_REPO DS4_COMMIT <<< "$(
  uv run python -c \
    'from ds4py.abi import pins; print(pins.UPSTREAM.repo, pins.UPSTREAM.commit)'
)"

if [ -d "$DS4_SRC/.git" ]; then
  git -C "$DS4_SRC" fetch origin
else
  git clone "$DS4_REPO" "$DS4_SRC"
fi
git -C "$DS4_SRC" checkout -f "$DS4_COMMIT"
```

For fork-specific work, replace `pins.UPSTREAM` with `pins.FORK` in the Python command.
The source pin then selects the matching fork repository and commit.

### ABI profiles and stale manifests

The native manifest records an explicit `abi_profile`. `ds4-v1` is the legacy
upstream/fork layout; `ds4-v2-qwen4` adds `ds4_engine_options.ngrams_in_ram`
and `ds4_sampling_options`. Compiled layout probes select the profile from the
actual source headers, and native open allocates the matching options layout.
The source commit alone is not ABI evidence.

The six Qwen4 identity, sampling, presence, and speculative symbols are
optional during generic compilation so the old fork can rebuild. They are
required when validating a `ds4-v2-qwen4` manifest. The downstream
`ds4_engine_sampling_defaults` symbol remains an optional extension because
pristine upstream does not provide it.

Rebuild both the library and manifest after changing pins or installing an
extension. A manifest without `abi_profile`, with an unknown profile, with a
missing v2 symbol, or with a shifted structure fails with `AbiMismatch` before
`dlopen`. Do not reuse an old manifest with a newly built library. Run
`ds4py build` for the selected source, then `ds4py check`.

### Qwen4 sampling and presence penalty

Qwen4-35B resolves native defaults on the engine worker. Thinking uses
`1.0/0.95/20/0/0` and non-thinking uses `0.7/0.8/20/0/1.5` for
temperature/top-p/top-k/min-p/presence-penalty. Explicit CLI values, including
`--top-k 0`, always win. Raw mode intentionally uses the same Qwen4 defaults as
the stock agent and Pax; this differs from the old raw generic defaults.
Set `--presence-penalty` to override the mode default. `Session.set_think`
re-resolves unset fields and preserves explicit overrides.

A new generation round calls `ds4_session_begin_sampling` once; reserve or
stop-sequence resume does not reset native presence bias. Only retained,
non-stop output tokens call `ds4_session_note_output`. Legacy v1 libraries skip
these calls only for zero presence and reject an explicit nonzero penalty.
Internal summaries never begin or record response presence sampling.

`--embedded-mtp` enables upstream's embedded MTP through `glm_mtp`; it defaults
to off and is distinct from Satyrn's tri-state `--mtp`. The programmatic option
is `ds4py.open(..., mtp=False)`. Speculative decode is selected only when MTP
is explicitly enabled, the native engine reports draft capacity above one, and
the speculative symbol is available. Logits hooks retain `PlainStep`. These configuration facts alone do
not prove that a native call returned multiple tokens; use the live acceptance
evidence for that claim.

### Mistral 5 memory and SSD-streaming options

The raw, stock agent, and Pax surfaces all forward the same prefill, SSD, and
vision-sidecar options to `EngineConfig`; there is no Satyrn-specific spelling.

| Option | Field | Native meaning |
| --- | --- | --- |
| `--prefill-chunk N` | `prefill_chunk` | Graph prefill chunk size; `0` keeps the native automatic selection. |
| `--ssd-streaming` | `ssd_streaming` | Opt in to SSD-backed routed-expert streaming (Metal/CUDA/ROCm only). |
| `--ssd-streaming-cold` | `ssd_streaming_cold` | Skip the default popularity-based expert-cache preload. |
| `--ssd-streaming-cache-experts N` | `ssd_cache_experts` | Request N dynamic expert cache slots. |
| `--ssd-streaming-cache-bytes N` | `ssd_cache_bytes` | Request an expert-cache byte budget. |
| `--ssd-streaming-full-layers N` | `ssd_full_layers` | Keep the first N routed layers fully resident; `0` disables, omitted is native auto. |
| `--ssd-streaming-preload-experts N` | `ssd_preload_experts` | Upfront popularity preload count. |
| `--vision FILE` | `vision_path` | Supply a vision-encoder GGUF or override the built-in encoder. |

The programmatic surface is `ds4py.open(..., prefill_chunk=0, ssd_streaming=False,
ssd_streaming_cold=False, ssd_cache_experts=0, ssd_cache_bytes=0,
ssd_full_layers=None, ssd_preload_experts=0, vision_path=None)` with matching
`EngineOpenOptions` fields. `ssd_full_layers=None` clears the native
`ssd_streaming_full_layers_set` flag; an explicit `0` sets the flag and the
value zero. Every other explicit zero retains its native meaning (for example
`prefill_chunk=0` selects native automatic sizing).

Invalid combinations are rejected before any native open: expert-cache and
full-layer options require `--ssd-streaming`, and `--ssd-streaming` requires a
Metal, CUDA, or ROCm backend.

These options are transport and configuration only. Nano runs resident by
default. With `--ssd-streaming`, Nano, Flash, and larger models stream routed
experts from SSD to stay within host memory, but a streamed layout must
keep enough memory headroom for the fixed weights, the context KV cache, and
the prefill workspace; a cache or full-layer request can still be reduced by
the native memory fitter. These are placement facts, not performance or
quality guarantees.

### Apply the Metal language-version patch

On macOS with `BACKEND=metal`, apply the patch that matches the selected source pin.
Apply it once to the clean source checkout before building `libds4` or `ds4-agent`.

For `pins.UPSTREAM`, run:

```bash
git -C "$DS4_SRC" apply \
  "$PWD/docs/patches/ds4-metal-language-version-upstream.patch"
```

For `pins.FORK`, run:

```bash
git -C "$DS4_SRC" apply \
  "$PWD/docs/patches/ds4-metal-language-version-fork.patch"
```

Do not apply both patches.
If you reset or check out the source again, apply the matching patch again.
Keep the same patched source tree for both native builds.
CPU and CUDA builds do not need these patches.

Metal chooses its default shader language from the SDK of the host executable.
The host executable is Nix Python in this environment.
The current Nix Python links against macOS SDK 14.4.
Metal can therefore select a language below Metal 3.2, even when `libds4` uses the macOS 15 SDK.
The macOS 15 deployment target does not change Nix Python's SDK metadata.

The pinned ds4 shaders use `memory_order_seq_cst` and `thread_scope_device`.
These features require Metal 3.2 on macOS 15.
Without explicit language selection, the native build can succeed but model loading or replay fails during shader compilation.
The patches select Metal 3.2 when the SDK and operating system support it.
They select Metal 4.0 on macOS 26 or later when the SDK supports it.

### Apply the CUDA host-register opt-out patch

Apply this patch on a CUDA host when `cudaHostRegister` fails or stalls on the no-copy path.
The vast.ai hosts showed this symptom.
Apply it once to the clean source checkout before building `libds4` or `ds4-agent`.

```bash
git -C "$DS4_SRC" apply --check \
  "$PWD/docs/patches/cuda-no-copy-host-register-opt-out.patch"
git -C "$DS4_SRC" apply --whitespace=error \
  "$PWD/docs/patches/cuda-no-copy-host-register-opt-out.patch"
```

The patch adds the `DS4_CUDA_DISABLE_HOST_REGISTER=1` runtime opt-out.
Set this variable in each shell that starts `ds4-agent` or loads `libds4`:

```bash
export DS4_CUDA_DISABLE_HOST_REGISTER=1
```

The opt-out selects the existing device-cache path instead of no-copy host registration.
The patch is a no-op when the variable is unset.
If you reset or check out the source again, apply the patch again.
Keep the same patched source tree for both native builds.
CPU and Metal builds do not need this patch.

## Build and check the native library

Set `DS4PY_HOME` to keep this test installation inside the checkout.
The build command installs the library, its manifest, and any backend support files.
The check command validates the native interface without opening a model.

```bash
export DS4PY_HOME="$PWD/.ds4py"
uv run ds4py build --src "$DS4_SRC" --backend "$BACKEND"
uv run ds4py check
```

Keep `DS4PY_HOME` set in the shell that runs the live tests.
The test fixtures use its library by default.
If you unset it, set `DS4_LIB` to the built library path instead.

## Build the matching agent

The live replay test compares Python token IDs with a trace from the C agent.
Build the agent from `DS4_SRC` with the backend that you selected.
Run the command for that backend:

```bash
case "$BACKEND" in
  cpu)
    make -C "$DS4_SRC" cpu
    ;;
  metal)
    make -C "$DS4_SRC" ds4-agent
    ;;
  cuda)
    make -C "$DS4_SRC" cuda CUDA_ARCH="${CUDA_ARCH:-native}"
    ;;
esac

export DS4_AGENT="$DS4_SRC/ds4-agent"
```

On macOS, the `ds4-agent` target builds the Metal agent.
The CPU and CUDA targets also build the other ds4 executables.
The CUDA command uses `CUDA_ARCH` from the environment or `native` when it is unset.

## Capture and replay a live trace

Use the exact `frozen-1221-quantized-DS4-Flash.gguf` model for the standard parity check.
Change the path below to its location on your machine.
Make sure that the machine has enough free memory for the model.
Metal reads shader files from the agent's working directory.
Run the agent from `DS4_SRC` in a subshell so your shell stays in the ds4-py checkout.

```bash
export MODEL="$HOME/models/frozen-1221-quantized-DS4-Flash.gguf"
export TRACE="$PWD/c-agent.trace"
rm -f "$TRACE"

(
  cd "$DS4_SRC"
  "$DS4_AGENT" --non-interactive --model "$MODEL" --backend "$BACKEND" \
    --ctx 4096 --tokens 2048 --temp 0 --seed 1 \
    --prompt 'Read README.md and report the project name.' \
    --trace "$TRACE"
)
```

Remove the old trace before each capture because `--trace` appends to an existing file.
The high token limit lets the model reach a natural stop or tool boundary.
The trace records the model path, prompt tokens, sampled tokens, and round boundaries.

Replay the trace through ds4-py:

```bash
DS4_TEST_MODEL="$MODEL" DS4_REPLAY_TRACE="$TRACE" \
  uv run pytest -m live tests/live/test_replay_parity.py -v
```

`DS4_TEST_MODEL` must resolve to the same model path that the trace records.
Replay uses the prompts from the C trace and does not execute parsed tool calls.
A successful replay ends with `1 passed`; a skipped test does not prove live parity.

The 27B model can produce `ds4-agent: failed to save system prompt KV: unsupported routed quantization for KV save`.
The agent continues without saving that KV cache.
This warning does not invalidate replay when capture completes and `pytest` reports `1 passed`.

See [`tests/live/REPLAY.md`](../tests/live/REPLAY.md) for trace semantics and bake-off captures.
When you report a result, include the backend, operating system, GPU or chip, and test output.
If a command fails, include its complete output rather than only the final error line.

## Tensor parallelism

Two identical machines (or two ranks on one host) run the same logical Mistral 5
model in lockstep, each owning one contiguous half of the routed experts. Rank 0
(the leader) is the normal frontend session; rank 1 (the worker) mirrors every
`sync`/`eval` over a TCP control socket, and per-token partials are exchanged at
the decode gates. Only Mistral 5 (and upstream Metal/CUDA models that expose the
transport) support this; it is never a CPU, ROCm, SSD-streaming, distributed, or
embedded-MTP path.

### Commands

Run the worker first (it dials the leader with retry), then the leader:

```bash
# rank 1: dedicated worker loop (no Python session)
uv run ds4py tp-worker -m "$MODEL" --metal -c 512 --lib "$LIB" \
  --tp-leader-host 127.0.0.1 --tp-leader-port 17017

# rank 0: normal raw generation that mirrors to the worker
uv run ds4py raw 'hello' -m "$MODEL" --metal -c 512 -n 16 --lib "$LIB" \
  --tp-role leader --tp-listen-port 17017
```

The stock agent and Pax accept the same `--tp-*` options through `ds4py.open`;
`python -m ds4py.tp_worker` is the equivalent of the `tp-worker` command.

Two Metal ranks on one Mac share one GPU, so the default busy-wait gates starve
each other and fail with `gate transport failed`. For such a test only, set
`DS4_TP_EVENT_GATES=1` and `DS4_TP_GATE_TIMEOUT_MS=60000` for both ranks, and give
the worker its own `DS4_LOCK_FILE`. It is much slower than one process.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--tp-role` | unset | `leader` or `worker`; required for any tensor parallelism. |
| `--tp-listen-host` | unset | Leader binds here (unset means `0.0.0.0`). |
| `--tp-listen-port` | unset | Leader listen port (leader requires a positive value). |
| `--tp-leader-host` | unset | Worker dials this leader host (worker requires it). |
| `--tp-leader-port` | unset | Worker dials this leader port (worker requires a positive value). |
| `--tp-transport` | `tcp` | `tcp`, `rdma`, or `auto`. ds4-py defaults to `tcp`; native upstream defaults to `auto`. |
| `--tp-rdma-device` | unset | verbs device for RDMA (requires `--tp-transport rdma`/`auto`). |
| `--tp-rdma-gid-index` | unset | local verbs GID index (requires `--tp-rdma-device`). |
| `--tp-debug-hash` | `0` | cross-check hidden state every N tokens (0 disables). |

Every explicit TP option is validated by one shared path (`cli_tp.resolve_tp_config`);
an option passed without `--tp-role` is rejected rather than dropped. A worker
role is rejected by every normal engine/session path (`ds4py.open`, raw, stock,
Pax) and only `ds4py tp-worker` may run one. A mismatched leader/worker model,
quantization, context, or gate schedule fails the transport hello before any
inference runs.

### Validation and lifecycle caveats

- Backend: Metal or CUDA only. `cpu` and `rocm` are rejected before native open.
- The leader binds the transport after the model opens and before the session is
  created, and keeps it for the engine lifetime. Close order is session free →
  STOP → engine close/unbind → transport free.
- The dedicated worker runs upstream's blocking `ds4_tp_worker_run`, which reads
  the control socket and cannot be interrupted by a signal. `ds4py tp-worker`
  therefore runs that open+loop in a new supervised process (not a fork, which
  has no Metal compiler on macOS): the parent handles
  SIGINT/SIGTERM, terminates and reaps the child, and the leader observes the
  worker's EOF and runs its own close path.
- The leader's transport accept has no upstream cancel API. During leader startup
  only, ds4-py installs a refcounted no-op SIGUSR1 handler and interrupts the
  worker thread with `pthread_kill` on shutdown so a hung accept fails cleanly
  instead of leaking the engine, listener, and instance lock. The original
  disposition is restored afterwards. This mechanism is skipped for a
  background-thread `ds4py.open`, which still opens but cannot be interrupted by
  signal; the process-level/CLI path is the supported cancellation surface.
