# Qwen4 upstream runtime design

| | |
| --- | --- |
| Date | 2026-12-18 |
| Status | Approved for implementation by the PR #63 implementation request |
| Upstream | `https://github.com/antirez/ds4.git` at `f9d70f7b2b962523c4d93624d1ff1651153031df` |
| Source plan | [satyrn-agent#63](https://github.com/satyrn-ai/satyrn-agent/pull/63) |

## 1. Intent

Adopt the reviewed upstream Qwen4-35B-A3B implementation without silently
changing the native ABI or confusing native configuration with actual
speculative decoding. The ds4-py stack has three independently reviewable
changes: ABI migration, thinking/sampling/chat parity, then embedded MTP.
Each branch is one layer of the local `gh stack` named `qwen4-upstream`.

## 2. Goals and non-goals

### Goals

- Build and validate the reviewed upstream and the existing `FORK` pin.
- Reject stale manifests and incompatible structure layouts before `dlopen`.
- Match upstream Qwen4 thinking, sampling, presence-penalty, compact-thinking,
  and grouped native tool-result behavior.
- Run real embedded speculative blocks through the existing tentative decode
  transaction, parser, transcript, RNG, and KV ownership paths.
- Carry the new settings through raw, stock agent, and Pax without changing
  defaults for existing models.

### Non-goals

- Deleting `FORK` support or accepting an old manifest as a new ABI.
- Porting Satyrn's Bonsai MTP or DFlash policy into ds4-py.
- Adding a public n-gram preload option or a Qwen4 exact-sampling switch.
- Changing Qwen3.8, Hermes, GLM, or DSML rendering.
- Claiming live inference, performance, or model quality from portable tests.

## 3. Approaches

### 3.1 Explicit manifest ABI profiles — selected

Add a required manifest ABI profile and two exact `ds4_engine_options`
layouts. The profile selects structure validation, native-open allocation,
and which newly added symbols are mandatory. A rebuilt old-fork manifest is
valid with the legacy profile; a rebuilt reviewed-upstream manifest requires
the new profile and its new core symbols. A manifest without the profile is
stale and fails with rebuild instructions.

This keeps old-fork compatibility without guessing from a filename or source
path. It also rejects unknown layouts instead of selecting whichever shared
library happens to load.

### 3.2 One newest layout for every library — rejected

Adding `ngrams_in_ram` to the single existing ctypes class would make old-fork
opens unsafe. Making every new symbol globally required would also prevent old
fork builds. Neither satisfies the compatibility requirement.

### 3.3 Source-commit-only dispatch — rejected

A commit identifies provenance, not the complete ABI of a patched or unknown
source tree. Compiled layout evidence and an explicit manifest profile are the
boundary contract; source commit remains informational identity.

## 4. ABI compatibility policy

The initial profile names are `ds4-v1` for the old upstream/fork layout and
`ds4-v2-qwen4` for the reviewed upstream layout. `Manifest.read` rejects a
missing or unknown profile. Build probes select the profile by compiling the
candidate structure layouts against the actual headers, not by reading
`source_commit`.

`ds4-v2-qwen4` adds `EngineOptions.ngrams_in_ram` immediately after
`cuda_tensor_parallel`; its default is false and no public option exposes it.
A profile-keyed map keyed by each structure's C name selects the complete
layout set for build probes and manifest validation. The v1 set excludes the
new sampling structure; the v2 set includes it. The newest ctypes classes stay
in the import-time typemap so binding declarations can be checked, while the
loader binds `ds4_engine_open`'s options argument as `c_void_p` and
`engine_options(config, profile=...)` allocates the profile's actual class.
`modelcheck` and its child process use that same profile and configuration.
This prevents both a v1 compile failure on an unknown sampling type and a
wrong-sized native open.

It also adds `SamplingOptions` with the exact upstream field order:

```text
temperature, top_p, min_p, presence_penalty: float
top_k: int
temperature_set, top_p_set, min_p_set, presence_penalty_set, top_k_set: bool
```

The following declarations are optional at generic probe time so the old fork
can rebuild, but are required when validating `ds4-v2-qwen4`:

- `ds4_engine_is_qwen4_35b`
- `ds4_apply_qwen4_sampling_defaults`
- `ds4_session_begin_sampling`
- `ds4_session_note_output`
- `ds4_session_eval_speculative`
- `ds4_engine_mtp_exact_sampling`

`ds4_engine_sampling_defaults` remains an optional downstream extension;
pristine upstream does not provide it. Existing extension discovery continues
to reject a provider that redeclares any core name.

`EngineInfo` gains read-only `is_qwen4_35b`, `mtp_exact_sampling`, and
`has_speculative` values. Legacy libraries report false for the first two;
`has_speculative` records actual `ds4_session_eval_speculative` availability.
These are capability evidence only; `mtp_draft_tokens`, `has_speculative`, or
`mtp_exact_sampling` alone never proves that speculative decode ran.
Manifest records and `ds4py check` use the profile's effective required set,
so v2 does not misleadingly report its mandatory symbols as optional.

Both pin fixtures and `KNOWN_HEADERS` are updated from the actual pristine
headers. Unknown-header warnings still require human review. Native build
reports record source commit, source/header hashes, library SHA-256, backend,
and commands; a portable fixture does not substitute for that evidence.

The upstream Metal language-version patch is retained only if the pristine
source still lacks the behavior. A refreshed patch is generated from a clean
application to the reviewed source, not hand-edited from old hunk contexts.

## 5. Thinking and resolved sampling

Qwen4-35B uses native effort mapping `NONE/LOW/MEDIUM/HIGH/MAX` to
`off/low/high/high/xhigh`. Numeric `--think-level` remains DeepSeek V4.1-only;
Qwen4-35B rejects it clearly rather than mapping it to high.

`SamplingPolicy` gains `presence_penalty: float = 0.0`. A frozen
`SamplingOverrides` record on `Engine` retains the original `None`-able user
values and explicit-set state, including `top_k=0`. `Engine.resolve_sampling`
calls `ds4_apply_qwen4_sampling_defaults` on the owner worker for Qwen4-35B
and returns a complete policy; native defaults fill only unset fields. Raw,
agent, and Pax install both the overrides and resolved policy on the engine.
The existing pure family defaults remain available for non-Qwen4 callers and
benchmark compatibility.

| Mode | temperature | top-p | top-k | min-p | presence penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| non-thinking | 0.7 | 0.8 | 20 | 0 | 1.5 |

The same resolved policy serves raw, agent, and Pax. `--presence-penalty` and
`DS4Settings.presence_penalty` use `None` for unset. `Session.set_think`
re-resolves the engine's stored overrides at the new mode and updates the
engine's current policy. The stock `DS4Model` composition follows that current
policy, including `presence_penalty` and per-request `ModelSettings` overrides;
a directly constructed model with a custom fixed policy retains its existing
behavior. The intentional Qwen4 raw default change is documented; other
families retain their existing defaults.

Effective numeric think modes above `THINK_LEVEL_BASE` are rejected for
Qwen4-35B after info is available, both at `ds4py.open` and
`Session.set_think`; CLI-only validation is insufficient.

## 6. Presence-penalty state

At the start of each non-resumed `GenerateJob`, the worker calls
`ds4_session_begin_sampling(session, presence_penalty)` exactly once. A resumed
job after reserve compaction or a paused round does not reset native bias.
`SummaryJob`, reserve-only work, and internal summary decode never call it.

Every retained, non-stop token that native evaluated is passed to
`ds4_session_note_output` exactly once. Prompt tokens, stop tokens, rejected
or rewound drafts, and summary tokens are excluded. Native retains ownership
of pending per-row bias during speculative verification; Python never applies
a second penalty.

On v1, zero/absent presence penalty skips unavailable begin/note calls. An
explicit nonzero presence penalty on a library without the presence symbols
fails clearly before generation; it is never silently ignored. Qwen4 native
default resolution runs only when Qwen4 identity and the symbol are present.

Portable tests pin new rounds, raw and chat, reserve resume, pause resume,
restore/fork, rewind, summary isolation, retained/discarded speculative
tokens, and a v1 fake with all three new presence/default symbols absent.

## 7. Native Qwen4 chat and tool results

`PromptBuilder` identifies Qwen4-35B through `EngineInfo.is_qwen4_35b` and uses
the native message renderer for compact assistant thinking and the native
`tool` role. All caller payloads remain plain-tokenized text.

All results from one assistant tool-call block remain one grouped `tool`
message. `MessageRenderer` routes Qwen4-35B through `PromptBuilder.tool_results`;
each body starts `Tool result N (name):\n`. The C agent adds one newline only
to a body that lacks one, and the native renderer adds its own final newline.
Payload text and boundaries match that exact sequence, including a body that
already ends in a newline. The old `"\n\n".join(results)`
boundary remains only on legacy paths. Literal role markers,
`</think><|im_end|>`, newlines, and multiple results have exact token fixtures.
Qwen3.8 keeps its `user + <tool_response>` token IDs; Hermes, GLM, and DSML
fixtures remain unchanged.

Upstream deliberately sets `sample_tool_syntax` for Qwen4-35B and therefore
does not switch to structural greedy sampling at tool openers.
`DecodeContext.sampling()` follows that exception for Qwen4-35B; Qwen3.8 and
other parser families keep their existing greedy transitions.

## 8. Embedded MTP configuration

The public engine API adds `ds4py.open(..., mtp: bool = False)`, stored in
`EngineConfig` and copied to `EngineOptions.glm_mtp`. The CLI option is
`--embedded-mtp`, a boolean defaulting to false. This is policy 2 from PR #63:
it avoids taking over Satyrn's existing tri-state `--mtp`. Stock, raw, Pax,
`EngineOpenOptions`, and `DS4Settings` forward the same value. Existing
`mtp_path` and `mtp_draft_tokens` meanings do not change.

Unsupported models or a native open that cannot enable the requested MTP path
fail with a diagnostic when `--embedded-mtp` is explicit. The model-inspection
child receives the same `mtp` value so native diagnostics are captured before
the parent open. Default-off sessions use `glm_mtp=false` and never select
`SpeculativeStep`.

## 9. Speculative native wrapper and decode step

`SessionHandle`, `NativeSession`, and `FakeNative` expose
`eval_speculative(first_token, max_tokens, eos_token, sampling, rng) ->
list[int]`. The ctypes wrapper calls the exact reviewed prototype with four
scalar sampling values, `accepted_cap=17`, and the caller's remaining budget.
For a positive status it returns exactly `accepted[:status]`; a negative status
raises `EngineError` with native error text. The step, which can inspect the
cancellation callback, turns a zero status without cancellation into
`EngineError("decode returned no tokens")`. Stop-first tokens never enter the
wrapper.

Production `SpeculativeStep` has `hooks_every_sample=False`; `generate()` keeps
its existing `PlainStep` replacement for ordinary and custom steps when logits
hooks exist. The concrete speculative step instead delegates to
`DecodeContext.requires_plain_decode`: a missing region predicate, a missing
stream, or any predicate that does not return exactly `False` forces one-token
decoding. A fully cooperative hook set may use native blocks in permitted
regions. When a block changes the requested region, the step rewinds before
the boundary token and replays it so the next sample recomputes logits at the
boundary position. Selection
requires both `EngineInfo.mtp_draft_tokens > 1` and
`EngineInfo.has_speculative`. `DecodeContext.remaining` is a public read-only
remaining-token budget. The step reads it before accepting the sampled first
token, because native `max_tokens` includes that token; at remaining one it
calls with budget one, never zero.

Each block uses `begin_staging()`, `stage()`, `publish()`, and `discard()`.
Native speculative evaluation already evaluates and commits the returned
block, so the step never calls ordinary `eval` for those returned tokens. The
step checks cancellation before every block and only falls back after a block
starts for the cooperative boundary or the exact-sampling restart below, which
rewind before the boundary token and replay it. Ordinary blocks leave native
position at `block_start + kept`. Only the retained
prefix publishes transcript/parser/event/sampled-history changes and calls
`note_output`. Stop, tool completion, malformed parser input, stop sequences,
token/context limits, native errors, rewind errors, and hook errors never
publish uncertain suffixes.

When a tool opener changes the greedy requirement inside an exact-sampling
block, the step applies upstream's replacement/re-evaluation restart only if
`mtp_exact_sampling && temperature > 0` and a later token remains
(`ti + 1 < ntok`). The cooperative boundary uses the same replay: when a staged
token flips the requested region, the step publishes the boundary prefix once,
rewinds to before the boundary token, and re-evaluates only that token to
restore logits before the next sample. The final block token is not
unnecessarily rewound and re-evaluated. Because Qwen4-35B itself has no
structural greedy transition, the reachable restart fixture uses a non-Qwen4
exact-sampling parser family; Qwen4 fixtures assert the upstream non-greedy
behavior instead.

Tests compare serial and speculative native position, transcript, sampled
history, parser state, ordered events, terminal reason, and RNG state. They
include three-token blocks, capacity 17, empty/native-error blocks,
stop-before, tools, malformed input, cancellation, reserve, resume, save and
restore, payload behavior after rewind, presence accounting, exact-sampling
restart, and hook fallback.

## 10. Delivery and evidence

Branches are stacked locally with:

```text
main
└─ qwen4-upstream/01-abi
   └─ qwen4-upstream/02-thinking-sampling
      └─ qwen4-upstream/03-embedded-mtp
```

Every runtime behavior starts with a focused RED test. Each layer runs its
focused tests, the complete static gate, the isolated-HOME portable suite, and
wheel packaging checks. PR 1 additionally builds/checks reviewed upstream and
old `FORK`; PR 3 records real multi-token native acceptance only if the model
and hardware are available. `gh stack submit --open` pushes and opens the
stack after the review loop. Missing live evidence is reported as `not run`,
never inferred from FakeNative.
