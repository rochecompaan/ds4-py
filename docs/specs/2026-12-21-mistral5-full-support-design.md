# ds4-py full Mistral 5 support design

| | |
| --- | --- |
| Date | 2026-12-21 |
| Status | Proposed for approval |
| Upstream | `https://github.com/antirez/ds4.git` at `dd23541a2df726dae82fbba1cbb4fb233a6e5f02` |
| Companion | satyrn-agent `mistral5/01-runtime-foundation` stack |
| Delivery | One eight-PR `gh stack`; no monolithic Mistral PR |

## 1. Intent

Adopt all Mistral 5 capabilities that belong in ds4-py's raw engine, stock
agent, and Pax runtime: Nano, Flash, and synthetic Mini; Tekken chat;
reasoning; native tools; embedded MTP; resident and SSD-streaming execution;
images and image-aware persistence; and two-rank tensor parallelism. Preserve
all existing model families and old native library profiles.

This is a full adoption, not a text-only preview. Portable doubles may
establish Python contracts, but each native capability needs real-library
evidence before it is described as working.

## 2. Goals, non-goals, and anti-goals

### Goals

- Support Mistral 5 Nano, Flash, and Mini identity on CPU, Metal, CUDA, and
  ROCm, subject to upstream backend feature support.
- Match upstream Tekken tokenization, chat ordering, reasoning effort,
  sampling defaults, tool syntax, history rendering, and tool-result payloads.
- Run embedded Mistral MTP through the existing tentative speculative decode
  transaction with exact parser/transcript/RNG/KV ownership.
- Expose sidecar/embedded vision, PNG/JPEG input, image tool results,
  compaction, save/switch/fork, and media-aware persistence.
- Expose prefill and SSD-streaming controls required for practical Flash use.
- Expose two-rank Metal/CUDA tensor parallelism, including a dedicated worker
  process and leader lifecycle.
- Add ROCm library builds; `rocm` remains a distinct manifest/backend identity
  even though native uses the CUDA backend enum value.
- Keep the existing v1 and Qwen4-v2 ABI profiles and old `FORK` support.
- Deliver reviewable stacked PRs with per-PR correctness and review evidence.

### Non-goals

- Port ds4's standalone C CLI, HTTP server, model converter, or downloader;
  upstream already owns those programs.
- Add general pipeline/distributed inference unrelated to Mistral two-rank TP.
- Change existing Qwen, Bonsai, DeepSeek, GLM, Mellum, or Hermes protocols
  except where a shared abstraction must become family-generic without changing
  their emitted bytes.
- Promise RDMA, full Nano/Flash quality, or performance from synthetic Mini.
- Modify upstream Mistral inference kernels in ds4-py. Satyrn's native patch
  migration owns downstream kernel integration.

### Anti-goals

- A pin update that silently routes Mistral through DeepSeek DSML.
- Reporting embedded MTP active when logits hooks forced `PlainStep`.
- Loading a text-only native KV payload as if it contained image-conditioned
  state.
- Executing an earlier valid Mistral tool call when a later call is malformed.
- Permanent dependencies on unmerged companion branches.
- Weakening existing tests or treating fake/native upstream CLI evidence as
  ds4-py live acceptance.

## 3. Approaches

### 3.1 Full adoption in dependency-ordered stack slices — selected

Land runtime identity/chat first, then tools, basic embedded MTP, memory
controls, vision core, vision agent/persistence, and TP. Put cooperative
Mistral MTP/think-hook integration last so the rest of the stack can proceed
while Qwen4 ds4-py PR #73 and Satyrn PR #72 remain open. Each branch adds one
usable contract and retains all earlier tests. Cross-repo Satyrn adoption pins
only the merged commit from the corresponding ds4-py slice.

### 3.2 Text/agent-only adoption — rejected by the requested scope

This is smaller but omits vision, Flash-friendly SSD configuration, TP, and
Satyrn MTP integration. The user explicitly requested all of them.

### 3.3 One monolithic PR — rejected

Native protocol, media ownership, persistence, and TP require independent
review. A single diff would hide regressions and make companion dependencies
unmanageable. The requested `gh stack` is the delivery structure.

### 3.4 A separate whole-round active-hook policy or native callbacks — rejected

A separate Satyrn-only hook mechanism would duplicate and diverge from open
Qwen4 ds4-py PR #73 / Satyrn PR #72. Native callbacks for every sampled token
would additionally complicate reentrancy, cancellation, GIL, and native-state
ownership. Reuse Qwen4's cooperative predicate after it merges: per-token hooks
use the plain path only where their mask is required, while native speculation
runs outside that region with rewind/publication protection. Opaque or mixed
hooks remain conservative.

### 3.5 Extend native KV format for images — rejected for ds4-py adoption

Upstream Mistral payload bytes contain language state but not image identities
or embeddings. Changing that format in ds4-py would create another downstream
native fork. Use the existing payload-less replay save path for image sessions;
text-only sessions retain native KV fast restore.

## 4. Runtime foundation and ABI

Update `abi/pins.py` to the reviewed upstream and record the actual `ds4.h` and
`ds4_kvstore.h` hashes. Add `ds4_tp.h` only in the TP slice, where its compiled
layout becomes part of the contract.

The public engine-options layout is unchanged at the reviewed pin. The existing
`ds4-v2-qwen4` profile therefore remains the layout profile; do not rename it or
invalidate existing manifests solely because it now also covers Mistral. Add
optional declarations for Mistral identity and model-id functions. Required
v1/v2 sets remain compatible with old sources. A rebuilt reviewed-upstream
manifest records the new symbols and Metal source bundle, including
`metal/mistral5.metal`.

`EngineInfo` gains `is_mistral5` and a Mistral model-id value. `family_of`
returns `mistral5` before the DeepSeek fallback. The existing Qwen4 sampling
helper is upstream's shared native helper for Qwen4 and Mistral; generalize the
Python capability name while preserving compatibility for current callers.

The existing model-inspection child also returns enough family identity to
reject an external `mtp_path` for Mistral before the parent native open. Mistral
has an embedded predictor, not a DeepSeek/Satyrn sidecar drafter; never silently
ignore or repurpose that path. Generic `mtp_draft_tokens` retains its native
meaning and default, while Satyrn separately rejects its own DFlash-only draft
settings after family detection.

Introduce save-record version 3 with an explicit model-family string in addition
to the existing numeric `model_id`. All newly supported Mistral and renumbered
downstream models write v3. Validation requires both family and numeric identity
for v3. For legacy v1/v2 records, 8/9 can only denote pre-Mistral downstream
dense qwen35/Bonsai: current variants 11/12 accept those records through an
explicit compatibility mapping, while Mistral 8/9 rejects legacy records without
a v3 family marker. Existing non-colliding model IDs retain their current checks.
This compatibility belongs in runtime foundation, before Satyrn renumbers its
native variants.

Add ROCm to `ds4py build` and `abi/Makefile.lib` using upstream's ROCm objects,
compiler/link variables, and backend identity. Reject unavailable toolchains
clearly. `EngineConfig.backend` and manifest validation retain the existing
`rocm -> DS4_BACKEND_CUDA` mapping.

## 5. Tekken chat, reasoning, and sampling

Use native tokenization and chat primitives; ds4-py does not implement Tekken.
The initial prompt order is:

```text
BOS
[SYSTEM_PROMPT]instructions[/SYSTEM_PROMPT]
[AVAILABLE_TOOLS]plain JSON schema array[/AVAILABLE_TOOLS]
[MODEL_SETTINGS]plain reasoning JSON[/MODEL_SETTINGS]
[INST]user text[/INST]
[THINK]  # only for enabled thinking
```

Only trusted delimiters use rendered tokenization. Instructions, schemas, model
settings payloads, user text, and tool payloads remain plain text boundaries.
Changing think mode before the first user turn rebuilds the system prefix in the
above order, not by moving settings ahead of system/tools.

Create one family marker abstraction used by the tool parser, display decoder,
stop-sequence scanner, history renderer, and summary masking. Mistral uses
`[THINK]` and `[/THINK]`; existing families retain their current bytes. Numeric
think levels remain DeepSeek V4.1-only. Native think-mode context normalization
handles Mistral LOW/HIGH/MAX without a Qwen-specific mapping.

Resolve Mistral sampling through `ds4_apply_qwen4_sampling_defaults` for every
think-mode change and explicit override set. Nano/Flash default to temperature
1, top-p 1, min-p 0.05; Mini retains 0.005. Explicit zero and all explicit-set
flags survive unchanged.

History restore removes the native assistant EOS before rebuilding sampled or
canonical assistant spans, then appends exactly one EOS when appropriate.
Tool results use `[TOOL_RESULTS]` wrappers and upstream's grouped `Tool result N
(name):\n` formatting. Compaction and restored assistant rendering must never
place content after EOS or leak control markup from payloads.

## 6. Native Mistral tool calls

Add `engine/tool_syntax/mistral.py` plus prompt and canonical rendering support.
The wire form is adjacent calls:

```text
[TOOL_CALLS]name[ARGS]{"argument": "value"}
[TOOL_CALLS]other[ARGS]{}
```

The parser recognizes `[TOOL_CALLS]` only outside thinking, accumulates the
complete adjacent group, and parses atomically at end of turn. It accepts JSON
whitespace where upstream does, preserves each call's exact raw stanza, decodes
typed JSON arguments, rejects duplicate argument keys, NUL, invalid Unicode and
excess nesting, and treats delimiters inside JSON strings as data. A malformed
or incomplete later call clears the whole group. Missing EOS after a call is an
error rather than an executable call.

Mistral does not request structural greedy sampling. The existing speculative
exact-sampling restart logic must therefore not manufacture a parser-policy
change for Mistral. Add every-byte and chunked fixtures from upstream, including
thinking, prose before calls, two calls, large write/edit strings, escaped
surrogates, malformed second calls, cancellation, and replay/fork snapshots.

`ToolPromptGenerator` emits `[AVAILABLE_TOOLS]` with a JSON array of
`{"type":"function","function":...}` entries. Stock agent and Pax use the same
parser, prompt, renderer, and error recovery. Family-specific compaction masks
Mistral tool and reasoning markers without changing existing summary contracts.

## 7. Embedded MTP and cooperative hooks

Reuse `SpeculativeStep` and `EngineConfig.mtp`; native reports two draft rows
for an enabled Mistral predictor. Selection still requires actual
`mtp_draft_tokens > 1` and `ds4_session_eval_speculative` availability. Tests
prove multi-token returns, serial/speculative parity, retained/discarded suffix
handling, parser state, stop tokens, tools, reserve/resume, RNG, payload replay,
and cancellation. CPU or unsupported open modes fail as upstream does.

The basic embedded-MTP PR retains the current conservative behavior for every
hook-bearing round. It does not add a new hook-removal or Satyrn-specific
activation API.

After Qwen4 ds4-py PR #73 and Satyrn PR #72 merge, rebase the final stack layer
onto that contract and generalize it for Mistral. A cooperative hook declares
when it needs per-token logits access. Before every native speculative block,
the current predicate must permit speculation; otherwise the exact single-token
plain path runs. If a native block opens a think region, publish only the safe
prefix, restore/replay the native boundary as Qwen4 does, and continue with
per-token hooks. Opaque hooks, mixed hook sets, custom steps, and hook-bearing
raw rounds retain conservative `PlainStep`.

The Mistral work reuses the same cooperative policy authority, retained-token
publication, exact-sampling restart, cancellation, presence accounting, and
fatal-state poisoning. It must not weaken Qwen4 behavior or claim that arbitrary
hooks ran for native drafted tokens.

## 8. Prefill, sidecar vision, and SSD-streaming options

Extend `EngineConfig`, `EngineOpenOptions`, raw/stock/Pax forwarding, model
inspection, and native option construction with:

- optional `vision_path`;
- `prefill_chunk` (zero retains native automatic selection);
- `ssd_streaming` and `ssd_streaming_cold`;
- expert-cache count and byte budget;
- full-layer and preload-expert controls where upstream exposes them.

Validate integer ranges, cache-option dependencies, backend support, and
explicit incompatible combinations before native open. Zero remains
meaningful and is not converted to `None`. Model inspection receives exactly
the same options as the parent open. Documentation explains Nano resident
choices and Flash SSD requirements, memory headroom, and the default 100k
context consequence.

These options are transport/configuration only; portable tests do not claim
Flash speed or quality.

## 9. Vision core and ownership

Add exact ctypes mirrors for `ds4_vision_embedding` and `ds4_vision_span` and
optional bindings for file/memory encoding, multimodal message append,
multimodal sync, prefix/fingerprint checks, and embedding destruction.

A native embedding has one owner at a time. Encoding returns an owning Python
wrapper. Successful multimodal append transfers ownership into a session-owned
span; failure restores ownership according to upstream's rollback contract.
Session reset/close frees all retained spans exactly once. Arrays and text-part
buffers stay alive for the complete native call. Non-finite encoder output and
native errors become `EngineError`/`VisionUnsupported` without committing a
partial transcript.

`Session.append_user` and `append_message` accept ordered text/image parts for
PNG/JPEG data. Native multimodal rendering returns tokens plus absolute image
spans. `SyncJob`, native restore, planning, and generation admission carry the
same span snapshot. All historical images participate in every multimodal
sync; text-only `ds4_session_sync` is never used for an image-conditioned
transcript.

For image sessions, disable every native state-reuse fast path, not only disk
save/restore: `Session.checkpoint`/`CheckpointJob`, `plan()` restore selection,
the snapshot borrow/restore in private summary generation,
`restore_native_tokens`, and the system-prefix KV payload cache. Native Mistral
snapshots omit image identities, and the vision-prefix helpers can validate a
live continuation but cannot restore identities absent from a snapshot.
`Session.checkpoint()` raises a clear `CheckpointError` for an image-conditioned
transcript; planning reports a full rebuild rather than a native restore.
`Session.file_payloads_supported()` is false while image state is present.

Restore and compaction therefore use full multimodal replay. Private summary
execution passes historical spans both when producing the summary and when
rebuilding the caller prefix; it never borrows the image-unaware native snapshot.
Token replacement after compaction re-renders/rebases spans transactionally
before publishing canonical messages. Text-only transcripts retain all existing
checkpoint and payload fast paths.

## 10. Vision in stock agent, Pax, and persistence

Accept supported `BinaryImage`/`BinaryContent`, data/media-backed `ImageUrl`,
and image-containing tool returns at the model boundary. Resolve media through
the existing harness media-store path; do not introduce unbounded or implicit
network fetching. Validate media type, byte limits, workspace policy, and
native encoder support before transcript commit.

Add a workspace-scoped `view_image` capability when native vision is available.
It returns a real image tool result and is available to stock and Pax without
bypassing read-only/workspace restrictions. Group mixed text/image tool results
through the native multimodal tool-message API. Pax image-turn error and
cancellation repair retains its existing position-based transaction.

Remove the blanket image-save refusal. Harness snapshots and media stores retain
canonical messages and original image bytes. For any image-conditioned session,
save with `payload_bytes=0` and remove any stale KV artifact; switch/fork renders
and re-encodes the restored media, then performs a full multimodal sync.
Text-only sessions keep native KV. Existing save format readers remain valid;
the established payload-less replay path is used instead of inventing an
image-unaware KV fast path.

Tests cover two images, reversed order, image/text ordering, distinct pixels,
tool-result images, media reload, save/new/switch/fork, compaction before and
after images, cancellation, malformed media, and a negative control proving
that text-only native payload loading is never used for image state.

Lift the existing `read_context_output(mode="image")` M5 gate in this same PR.
For a vision-capable model, context-paging image recovery returns the recovered
attachment as a real image tool result through the same multimodal path. Models
without native vision retain the existing explicit error. Update the rolling
window contract and its tests; no M5-gated image feature remains intentionally
blocked in the full adoption.

## 11. Two-rank tensor parallelism

Add the `ds4_tp.h` fingerprint and exact `ds4_tp_identity` layout. Implement
leader transport creation after native model open and before session creation:
read model identity and gate schedule, create the transport, bind it, and retain
it for the engine lifetime. Close in upstream order: stop session work, send
stop when healthy, close/unbind the engine, then free the transport.

Expose leader options for listen address/port, leader address/port, TCP/RDMA,
RDMA device/GID, and debug hash. Validate native incompatibilities with SSD,
distributed mode, MTP, and CPU. Do not silently fall back from an explicitly
requested transport or role.

Add a dedicated `ds4py tp-worker` command. It opens the same model/options and
runs upstream's blocking worker loop rather than creating a normal Python
session. Signal and error paths terminate both ranks without abandoning native
work. Raw/stock/Pax leader configuration shares the same `EngineOpenOptions`.

A same-host TCP synthetic Mini acceptance test compares one-rank and two-rank
outputs and exercises multimodal sync, rewind/rebuild, cancellation, and clean
shutdown. RDMA acceptance is separate and recorded only on suitable pairs.

## 12. `gh stack` delivery

The ds4-py stack is:

```text
main
└─ mistral5/01-runtime-foundation
   └─ mistral5/02-native-tool-calls
      └─ mistral5/03-embedded-mtp
         └─ mistral5/04-memory-options
            └─ mistral5/05-vision-core
               └─ mistral5/06-vision-agent-persistence
                  └─ mistral5/07-tensor-parallel
                     └─ mistral5/08-cooperative-mtp
```

The final cooperative-MTP layer is the only layer that waits for Qwen4 ds4-py
PR #73 and Satyrn PR #72. All lower layers can be implemented and reviewed in
parallel with those Qwen4 PRs. Each PR contains implementation, focused tests,
documentation, full portable verification, and its own review-loop evidence.
Keep mechanical formatting
separate from behavioral commits. Use `gh stack submit --open` for the stack
and `gh stack rebase`/`sync` when lower layers change; never flatten later
layers into the bottom PR.

Satyrn's permanent ds4-py dependency advances only after the required ds4-py
layer merges, starting with runtime foundation in its native/variant PR so
legacy save identity cannot collide. Until then, native development may use a
separately recorded companion checkout, but no unmerged feature-branch pin is
committed.

## 13. Verification and evidence

Every runtime behavior starts with a focused failing test. Each layer runs its
focused tests, the complete static gate, isolated-HOME portable suite, and wheel
packaging checks. ABI layers build reviewed upstream and old FORK. Native layers
run `ds4py check` and record source commit, header hashes, library SHA-256,
backend, model identity, and commands.

M6 Mac mini evidence uses the new macOS/Metal SDK and synthetic Mini for Metal
text, tools, MTP, vision, SSD, and same-host TCP TP. Full Nano acceptance needs
a suitable 64/128 GiB Metal host. Flash SSD acceptance needs a suitable large
Metal host or DGX Spark. CUDA and ROCm gates run on their respective hardware.
Record unavailable full-model or RDMA gates as `not run` with the missing input;
never substitute fake or upstream CLI results for ds4-py acceptance.

The final report separates portable, build, real generation, actual multi-token
MTP, image correctness, replay persistence, TP, performance, and model quality.

## 14. Decisions left to the builder

The builder may choose internal module/class names, narrow shared helper
refactors, exact CLI argument dest names, media size limits consistent with
existing workspace policy, and whether generic native vision also benefits
other already-capable families. These choices must not change the wire bytes,
ownership boundaries, stack order, old-family behavior, or evidence requirements
above without returning to the approved design.
