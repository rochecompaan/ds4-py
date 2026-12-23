# Qwen4 Upstream Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adopt reviewed upstream Qwen4 ABI, native runtime parity, and embedded MTP in three stacked ds4-py pull requests.

**Architecture:** A manifest-selected ABI profile protects old-fork and new-upstream opens. Worker-resolved native sampling and rendering feed the existing session facade; a production speculative step uses the existing tentative decode transaction rather than adding a second parser or history path.

**Tech Stack:** Python 3.14, ctypes, pytest, native C compile/layout probes, devenv, uv, gh stack.

**Spec:** [Qwen4 upstream runtime design](../specs/2026-12-18-qwen4-upstream-runtime-design.md)

## Global Constraints

- Use only upstream `f9d70f7b2b962523c4d93624d1ff1651153031df` for the new pin.
- Retain `FORK` support through explicit `ds4-v1` and `ds4-v2-qwen4` manifest profiles; reject stale manifests before `dlopen`.
- Keep `ngrams_in_ram=false`, MTP default off, and do not change `mtp_path` or `mtp_draft_tokens` semantics.
- Use `--embedded-mtp`; do not register or redefine Satyrn's `--mtp`.
- Use existing `DecodeContext` staging/publish/discard ownership and the engine worker for every native call.
- Write each focused test first, watch it fail for the missing behavior, implement the smallest correction, and rerun it.
- Run project commands through `devenv shell --` and locked uv dependencies.
- Do not claim native or live parity from portable tests.

## Review Focus

- Old or unknown manifests must fail with migration instructions instead of loading a shifted `EngineOptions`; Task 1 pins missing/unknown profiles and both compiled layouts.
- Explicit zero and explicit user sampling values must survive native defaulting and think-mode changes; Task 2 pins every field, including `top_k=0`.
- Presence bias must survive reserve/pause resume and exclude stop, summary, and discarded speculative tokens; Tasks 2 and 3 pin call sequences and retained token IDs.
- Multi-token terminal suffixes must not leak into transcript, parser, events, RNG, or native position; Task 3 compares full serial/speculative state.
- Qwen4 payload role markers and newlines must remain plain text with exact grouped-result boundaries; Task 2 pins exact token fixtures and Qwen3.8 non-regression.

---

### Task 1: Upstream pin and ABI migration

**Files:**
- Modify: `src/ds4py/abi/pins.py`, `src/ds4py/abi/build.py`, `src/ds4py/abi/manifest.py`, `src/ds4py/abi/probe.py`, `src/ds4py/abi/check.py`
- Modify: `src/ds4py/_native/structs.py`, `src/ds4py/_native/bindings.py`, `src/ds4py/_native/typemap.py`, `src/ds4py/_native/api.py`, `src/ds4py/_native/loader.py`, `src/ds4py/_native/protocol.py`, `src/ds4py/_native/modelcheck.py`
- Modify: `src/ds4py/_native/fake.py`, `src/ds4py/engine/session.py`
- Modify: `tests/conftest.py`, `tests/fixtures/ds4-headers/upstream/`, `tests/abi/`, `tests/native/`
- Modify: `docs/patches/ds4-metal-language-version-upstream.patch`, `docs/development.md`
- Create: `docs/specs/2026-12-18-qwen4-upstream-runtime-design.md`, this plan

**Interfaces:**
- Produces: `Manifest.abi_profile`, profile-specific structure layouts, `EngineInfo.is_qwen4_35b`, `EngineInfo.mtp_exact_sampling`, `EngineInfo.has_speculative`, and the six new optional-at-probe/required-on-v2 bindings.
- Produces: native `eval_speculative` is declared and layout-checked here, but no runtime decode behavior uses it until Task 3.

- [ ] **Step 1: Write failing ABI profile and new-binding tests**

Add tests that missing/unknown `abi_profile` raises `AbiMismatch` with `ds4py build`; compiled old-fork headers select `ds4-v1`; new upstream headers select `ds4-v2-qwen4`; v1 accepts rebuilt legacy symbols; v2 rejects each absent new required symbol; and v2 validates `ngrams_in_ram` plus `SamplingOptions` offsets. Add `EngineInfo` capability tests and extension-core redeclaration coverage if any extension name moves.

Run: `uv run --frozen --extra agent pytest tests/abi/test_manifest.py tests/abi/test_probe.py tests/native/test_typemap.py tests/native/test_api.py -q`
Expected: FAIL because profiles, new fields, structures, and bindings do not exist.

- [ ] **Step 2: Implement profile-selected ABI validation and structures**

Add legacy and current engine-options classes with the exact field order from the spec. Make manifest profile required, choose profile-keyed layout maps by C structure name, and enforce the v2-only required symbol set while retaining optional generic probes for v1. Exclude `SamplingOptions` from v1 probes. Keep the newest classes in the import-time typemap, bind the open-options pointer as `c_void_p`, and allocate the actual profile class in both parent and `modelcheck` child opens. Persist/report effective profile requiredness. Keep `ds4_engine_sampling_defaults` extension-owned. Update loader/build/probe/check call chains and manifest fixtures so validation and native open use the same profile.

Run the Step 1 command. Expected: PASS.

- [ ] **Step 3: Update the pin, known headers, fixtures, and native info**

Copy headers from the pristine reviewed commit, record their SHA-256 values in `KNOWN_HEADERS`, and update `UPSTREAM.commit`. Add exact new prototypes and read-only info capabilities with false legacy fallbacks. Keep default runtime sampling and `glm_mtp` behavior unchanged.

Run: `uv run --frozen --extra agent pytest tests/abi tests/native -q`
Expected: PASS, including both header fixture families.

- [ ] **Step 4: Refresh Metal patch and migration documentation**

Apply the existing Metal language-version change to a clean reviewed-upstream scratch checkout only if `git apply --check` succeeds and upstream lacks the behavior; regenerate its diff from that application. Document both profiles, stale-manifest migration, new optional/required policy, and the continued Metal patch requirement.

Run: `git -C <pristine-scratch> apply --check docs/patches/ds4-metal-language-version-upstream.patch` from the repository with resolved paths.
Expected: PASS for the regenerated patch against the reviewed upstream.

- [ ] **Step 5: Verify ABI/build gates and commit**

Run focused ABI/native tests, then:

```bash
uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
HOME=/tmp/ds4-quality-empty-home uv run --frozen --extra agent pytest -m "not build and not live" -q
DS4_SRC_UPSTREAM=<pristine-upstream> uv run --frozen --extra agent pytest tests/abi/test_build.py -m build -q
DS4_SRC_FORK=<pristine-fork-3e61e09> uv run --frozen --extra agent pytest tests/abi/test_build.py -m build -q
```

Expected: static and portable suites pass; both native source builds/checks pass. Record exact source/header/library identities and explicit not-run live-model checks in the handoff. Commit `feat!: add profiled Qwen4 upstream ABI` on `qwen4-upstream/01-abi`.

### Task 2: Qwen4 thinking, sampling, presence, and chat parity

**Files:**
- Modify: `src/ds4py/engine/sampling.py`, `src/ds4py/engine/session.py`, `src/ds4py/engine/chat.py`, `src/ds4py/engine/decode.py`
- Modify: `src/ds4py/engine/prompt.py`, `src/ds4py/message_rendering.py`, `src/ds4py/model.py`, `src/ds4py/agent_cli.py`, `src/ds4py/cli.py`, `src/ds4py/raw.py`, `src/ds4py/agent_composition.py`
- Modify: `src/ds4py/pax_launcher.py`, `src/ds4py/pax_plugin.py`, native fakes and API wrappers as needed
- Modify: `bench/restore_history.py`, `bench/self_replay.py`, `bench/ds4py_reference_driver.py` only where the sampling resolver interface requires it
- Test: focused sampling, prompt, decode, session, CLI, composition, and Pax tests

**Interfaces:**
- Consumes: Task 1 Qwen4 identity, native sampling/presence bindings, and `EngineInfo` capabilities.
- Produces: `SamplingOverrides`, `SamplingPolicy.presence_penalty`, worker-resolved mode defaults, grouped Qwen4-35B native tool rendering, and begin/note output calls used by Task 3.

- [ ] **Step 1: Write failing default-resolution and CLI tests**

Add `test_qwen4_sampling_defaults_and_explicit_overrides` for both thinking tables and every explicit override, including `top_k=0`. Add raw/agent/Pax parity, presence-penalty serialization/forwarding, and `test_qwen4_numeric_think_level_is_rejected` at both open and `Session.set_think`. Add `Session.set_think` tests proving defaults change while explicit values survive, stock `DS4Model` observes the new policy and presence survives `_request_config`, and fixed custom model sampling does not change. Add a v1 fake with absent default/presence symbols: zero presence decodes, nonzero presence rejects clearly, and no missing symbol is called.

Run the named tests with `uv run --frozen --extra agent pytest ... -q`.
Expected: FAIL because presence policy and native default resolution are absent.

- [ ] **Step 2: Implement worker-owned sampling resolution and option plumbing**

Add frozen `SamplingOverrides` as the engine-owned raw `None`-able input. Resolve `ds4_apply_qwen4_sampling_defaults` on the owner worker with explicit-set flags, store presence in `SamplingPolicy`, and share one resolver across raw, agent, Pax, and `set_think`. Make stock `DS4Model` follow current engine policy while preserving per-request and fixed-custom policies. Guard absent v1 presence symbols and reject explicit nonzero presence. Keep non-Qwen4 policies unchanged and reject numeric think levels for Qwen4 at open and `set_think`.

Run Step 1 tests. Expected: PASS; existing Qwen3.8/GLM sampling tests remain PASS.

- [ ] **Step 3: Write failing presence lifecycle tests**

Pin exactly one begin call for new raw and chat rounds, none for resume/summary/compaction, and one note call per retained non-stop evaluated token. Include raw `test_presence_penalty_counts_only_committed_tokens`, `test_presence_penalty_survives_reserve_resume_without_reset`, restore/fork, rewind, stop token, and summary-on-same-session cases.

Run focused decode/session/raw tests. Expected: FAIL on missing or extra native calls.

- [ ] **Step 4: Implement presence calls at generation and commit boundaries**

Call begin only for non-resumed `GenerateJob`; call note from the retained-token commit/publish path, not native draft production. Keep internal summaries isolated and leave native pending-row bias untouched.

Run Step 3 tests plus `tests/engine/test_tentative_decode.py tests/engine/test_multi_token_step.py`. Expected: PASS.

- [ ] **Step 5: Write failing native chat/tool fixtures**

Add `test_qwen4_35b_tool_result_uses_native_tool_role` with multiple grouped results and exact newline/header fixtures, compact `</think><|im_end|>` and literal-marker cases, plus `test_qwen38_tool_rendering_is_unchanged` and Hermes/GLM/DSML controls. Pin upstream Qwen4-35B non-greedy tool-syntax sampling and the unchanged Qwen3.8 greedy transition.

Run focused prompt/message-rendering tests. Expected: FAIL only for Qwen4-35B parity.

- [ ] **Step 6: Implement Qwen4-35B native rendering**

Use `is_qwen4_35b` and native role rendering while plain-tokenizing payload text. Route `MessageRenderer` through `builder.tool_results` for Qwen4-35B, join grouped results with one newline, and let native rendering add the final newline. Preserve one grouped message and other family branches. Exempt Qwen4-35B from parser-driven structural greedy sampling to match upstream.

Run Step 5 tests. Expected: PASS with unchanged Qwen3.8 token IDs.

- [ ] **Step 7: Verify and commit**

Run all focused engine/prompt/agent/Pax tests, the complete static gate, and isolated-HOME portable suite. Expected: all pass. Commit `feat: match Qwen4 native runtime policy` on `qwen4-upstream/02-thinking-sampling`.

### Task 3: Embedded MTP with production SpeculativeStep

**Files:**
- Modify: `src/ds4py/_native/protocol.py`, `src/ds4py/_native/api.py`, `src/ds4py/_native/fake.py`
- Modify: `src/ds4py/engine/session.py`, `src/ds4py/engine/decode.py`, `src/ds4py/agent_composition.py`, `src/ds4py/agent_cli.py`, `src/ds4py/raw.py`
- Modify: `src/ds4py/pax_launcher.py`, `src/ds4py/pax_plugin.py`
- Test: `tests/engine/test_multi_token_step.py`, tentative-decode and prompt/sampling suites, native API/fakes, CLI/Pax tests

**Interfaces:**
- Consumes: Tasks 1–2 native wrapper declarations, info capabilities, presence policy, and staging transactions.
- Produces: `SessionHandle.eval_speculative(...) -> list[int]`, `DecodeContext.remaining`, `SpeculativeStep`, and default-off `mtp` configuration through every required frontend.

- [ ] **Step 1: Write failing configuration and native-wrapper tests**

Test `ds4py.open(..., mtp=False)` gives `glm_mtp=false`, true forwards through engine/stock/raw/Pax/modelcheck, and Satyrn can still register `--mtp` without conflict. Test the exact speculative scalar arguments, remaining budget, `accepted_cap=17`, returned `accepted[:status]` IDs, negative native error, step-owned zero-token/cancellation behavior, and no stop-first call. Add a remaining-one case proving the native budget is read before first-token acceptance and never becomes zero.

Run focused native/config tests. Expected: FAIL because the option and wrapper are absent.

- [ ] **Step 2: Implement option forwarding and the exact native wrapper**

Add the API/config fields and wrappers to protocols, native implementation, and fakes. Keep external `mtp_path`/draft settings unchanged and select no new decode step yet.

Run Step 1 tests. Expected: PASS.

- [ ] **Step 3: Write failing step-selection and budget tests**

Test default/off and `mtp_draft_tokens <= 1` retain `PlainStep`; supported MTP with `has_speculative=true` selects `SpeculativeStep`; a library without the symbol never selects it; opaque logits hooks force one-token decoding; cooperative hooks permit native blocks only outside their selected regions; Qwen4-off never calls speculative eval. Add `test_speculative_step_honors_remaining_budget` and `DecodeContext.remaining` read-only coverage.

Run `tests/engine/test_multi_token_step.py` and focused selection tests. Expected: FAIL because production selection/remaining API is absent.

- [ ] **Step 4: Implement minimal block loop and selection**

Add `SpeculativeStep.hooks_every_sample=False`, cancellation before blocks, stop-first handling, and remaining-budget reads before accepting the first token. Native owns evaluation of the entire returned block: do not call ordinary `eval` for returned tokens. Use staging around returned blocks, publish only retained prefixes, and note only retained output. Select only with `mtp_draft_tokens > 1 && has_speculative`. Cooperative region transitions after a native block rewind and re-sync the retained prefix before resuming one-token hook invocation.

Run Step 3 tests. Expected: PASS.

- [ ] **Step 5: Add RED terminal-boundary and failure-parity tests**

Add `test_speculative_step_matches_plain_at_stop_and_tool_boundaries` plus three-token/17-capacity/empty/error, stop-before, token/context limits, malformed parser, stop sequences, cancellation, reserve/resume, save/restore, payload-after-rewind, and failure-injection cases. Compare native position, transcript, sampled history, parser state, event order, reason, and RNG. Pin Qwen4's non-greedy upstream control separately from a reachable non-Qwen4 exact-sampling greedy-restart fixture.

Run focused speculative tests. Expected: each new case fails for its named missing boundary behavior.

- [ ] **Step 6: Implement retained-prefix rewind and exact-sampling restart**

Use native rewind to `block_start + kept`, publish/discard according to certain state, and never emit uncertain suffixes. Add upstream greedy replacement/re-evaluation restart only for `mtp_exact_sampling && temperature > 0 && ti + 1 < ntok`; publish the boundary prefix once, rewind before it, and re-evaluate only that boundary token before restarting. Preserve retained/discarded presence accounting and do not ordinary-eval native-returned block tokens.

Run Step 5 tests and the complete engine suite. Expected: PASS.

- [ ] **Step 7: Verify portable, packaging, and native evidence**

Run focused ABI/native/engine/prompt/agent/Pax tests, complete static gate, isolated-HOME portable suite, `uv build --wheel`, and the `Makefile.lib` wheel-membership check. Run real Qwen4 acceptance only with the exact upstream BF16-n-gram artifact, reserved process/hardware lock, `--ctx 16384` or larger, and test-only proof that one speculative call returned at least two tokens; otherwise record `not run` and why.

Expected: all executed portable/build checks pass; no MTP activity is inferred from configuration, speed, or `EngineInfo`. Commit `feat: add upstream embedded speculative decoding` on `qwen4-upstream/03-embedded-mtp`, then run the repository review loop on the whole stack.
