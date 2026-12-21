# ds4-py Full Mistral 5 Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver full Mistral 5 runtime, agent, media, SSD, ROCm, and TP support as eight reviewable stacked PRs.

**Architecture:** Native ds4 owns tokenization, inference, MTP, vision encoding, and transports. ds4-py adds exact ABI mirrors, family protocol adapters, transactional session/media ownership, and generic raw/stock/Pax configuration; no Mistral inference or wire protocol is duplicated downstream.

**Tech Stack:** Python 3.14, ctypes, pytest, devenv + uv, upstream C/Metal/CUDA/ROCm, Pydantic AI harness/Pax, `gh stack`.

**Spec:** `docs/specs/2026-12-21-mistral5-full-support-design.md`

## Global Constraints

- Reviewed upstream is exactly `dd23541a2df726dae82fbba1cbb4fb233a6e5f02`.
- Keep `ds4-v1`, `ds4-v2-qwen4`, old FORK, and every old-family wire format compatible.
- Use `TypeIs`, never `TypeGuard`; keep `Any` at reviewed ctypes boundaries only.
- Every behavior starts with a focused RED test; never weaken an existing test.
- Use `devenv shell -- uv run --frozen --extra agent ...` and the complete static gate.
- Do not commit an unmerged companion branch pin or claim live support from fakes.
- One writer per worktree. Implement in `ds4-py/.worktrees/mistral5-stack`.
- Each PR has its own review-loop evidence at its current head.

## Review Focus

1. Old Qwen/GLM/DeepSeek/Hermes marker and tool bytes must remain unchanged; Tasks 1–2 run parameterized old-family golden tests.
2. Native embedding ownership on partial append/sync failure must neither leak nor double-free; Task 5 tests every transfer index and close/reset path.
3. Image-conditioned snapshots must never bypass multimodal replay; Tasks 5–6 assert zero native payload/checkpoint loads.
4. TP partial startup, peer mismatch, and cancellation must close both ranks; Task 7 runs process-level negative controls.
5. Sidecar MTP, SSD, TP, and backend incompatible options must fail before parent native open; Tasks 1, 4, and 7 pin diagnostics and absence of parent open calls.

---

### Task 1: PR 1 runtime foundation

**Files:**
- Modify: `src/ds4py/abi/pins.py`, `abi/build.py`, `abi/Makefile.lib`, `_native/{bindings,protocol,structs,api,fake,fake_chat,modelcheck}.py`
- Create: `src/ds4py/engine/chat_markers.py`
- Modify: `engine/{session,prompt,decoder,stream,compaction}.py`, `engine/tool_syntax/base.py`, `message_rendering.py`, `model.py`, `store.py`, `runtime_persistence.py`, `runtime_restore.py`
- Test: `tests/abi/`, `tests/native/`, `tests/engine/{test_prompt,test_sampling,test_session,test_decode_tools}.py`, `tests/agent/test_restore.py`

**Interfaces:**
- Produces `EngineInfo.is_mistral5: bool`, `EngineInfo.mistral5_model_id: str | None`, and `EngineInfo.has_native_sampling_defaults: bool`.
- Produces `ModelInspection(is_mistral5: bool)` and `inspect_model(...) -> ModelInspection`.
- Produces `ChatMarkers(think_open: bytes, think_close: bytes)` and `chat_markers(info: EngineInfo) -> ChatMarkers`.
- Produces `EngineHandle.apply_native_sampling_defaults(mode: int, options: SamplingOptionsInput) -> SamplingOptionsInput`; retain the Qwen4-named method as a compatibility alias.
- Produces save v3 `SaveRecord.model_family: str | None`; v3 requires a nonempty family, while v1/v2 use `None`. `build_save_record` selects v3 only when passed a family (Mistral or renumbered downstream IDs 11/12); every other writer remains v2 so old readers can consume it.

- [ ] **Step 1: Write failing ABI, identity, inspection, and sidecar rejection tests.** Pin upstream hash `e66a7474c1590c0ddef043616a1629c9fd3de2b9e9bacd7fe67a0775d95da0e1`, variant-independent v2 layouts, Nano/Flash/Mini IDs, and `inspect_model` rejecting `mtp_path` before parent open for Mistral.

- [ ] **Step 2: Run focused tests and verify RED.** Run `pytest tests/abi tests/native/test_api.py tests/native/test_loader.py -q`; expect missing Mistral fields/bindings and inspection result.

- [ ] **Step 3: Implement pins, optional bindings, native info, and JSON model inspection.** Reconstruct `EngineConfig` in the child through validated plain data, emit only the inspection JSON on stdout, and close the child engine before returning. Raise `EngineError` on Mistral `mtp_path` in `LibNative.open_engine` before the parent open.

- [ ] **Step 4: Add ROCm build coverage and implementation.** Test `build_library(..., backend="rocm")` selects upstream ROCm objects/linkage and manifest backend `rocm`; keep unavailable-toolchain errors explicit. Run focused build tests, then compile on ROCm hardware when available.

- [ ] **Step 5: Write RED chat/sampling golden tests.** Assert exact BOS→system→tools→settings→INST ordering, `[THINK]` streaming markers, Nano/Flash min-p 0.05, Mini 0.005, explicit-zero preservation, restored assistant EOS placement, and unchanged old-family goldens.

- [ ] **Step 6: Implement `ChatMarkers` and native Mistral chat/sampling.** Thread the marker value through parser/display/stop-scan/history/summary call sites, use native rendered/plain tokenization boundaries, and resolve sampling through the generalized native helper on every think change.

- [ ] **Step 7: Write RED save-identity collision tests.** Cover v3 family+ID round trips, old dense/Bonsai 8/9 accepted only on current 11/12, Mistral 8/9 rejecting family-less legacy records, non-colliding v1/v2 behavior, and DeepSeek/GLM/Qwen3.8/Hermes writers remaining v2 and readable by the old reader.

- [ ] **Step 8: Implement save v3 and validation.** Keep `SAVE_FORMAT_VERSION = 2` for family-less writers, add a distinct v3 constant for family-bearing records, pass a family only for Mistral/renumbered downstream models, and make render restore use the same validated family decision as KV restore.

- [ ] **Step 9: Verify and commit.** Run focused tests, full static gate, isolated-HOME portable suite, `uv build --wheel`, and ABI builds for reviewed upstream and old FORK. Commit as `feat: add Mistral 5 runtime foundation` and run the PR review loop.

### Task 2: PR 2 native Mistral tool calls

**Files:**
- Create: `src/ds4py/engine/tool_syntax/mistral.py`
- Modify: `tool_syntax/{base,render}.py`, `engine/{tool_prompt,prompt,compaction,decode,stream}.py`, `message_rendering.py`, `_native/fake_chat.py`
- Test: create `tests/engine/test_mistral_tools.py`; modify prompt, rendering, agent, and Pax tests

**Interfaces:**
- Consumes Task 1 `EngineInfo.is_mistral5` and `ChatMarkers`.
- Produces `Mistral(ToolParser)` with atomic EOS finalization and canonical `render_tool_call("mistral5", name, args)`.
- Extends `ToolParser.finish(*, end_of_turn: bool = False)`; `DecodeContext` tracks `terminal_eos = token == ctx.eos()` through accept/finish and `_DecodeOverlay`, and `RoundStream.finalize` receives that identity. Old parsers ignore the flag and retain their behavior; Mistral commits calls only for true native EOS.

- [ ] **Step 1: Add the branch with `gh stack add mistral5/02-native-tool-calls`.**
- [ ] **Step 2: Write RED upstream fixtures.** Cover every-byte splits, prose/reasoning, adjacent calls, JSON strings containing delimiters, typed args, duplicate keys, NUL/Unicode/depth errors, malformed second call clearing all calls, missing EOS, and a non-EOS think-control stop after a complete call.
- [ ] **Step 3: Implement the atomic parser and canonical renderer.** Preserve raw stanzas, disable structural greedy sampling, retain fork/capture/restore behavior, and pass the terminal EOS distinction through stream finalization so `max_tokens` cannot commit calls.
- [ ] **Step 4: Write and implement tool-prompt/history/compaction tests.** Assert `[AVAILABLE_TOOLS]` plain schema payloads, grouped `[TOOL_RESULTS]`, no marker leaks in private summaries, and identical stock/Pax behavior.
- [ ] **Step 5: Run focused and complete gates, commit `feat: support Mistral 5 native tool calls`, and review the PR.**

### Task 3: PR 3 basic embedded MTP

**Files:**
- Modify: `tests/engine/test_speculative_step.py`, `tests/native/test_api.py`, `tests/agent/test_noninteractive.py`
- Modify only as evidence requires: `engine/decode.py`, `_native/api.py`, `raw.py`, `agent_composition.py`

**Interfaces:**
- Consumes native `eval_speculative` and Task 2 parser.
- Produces proven basic `EngineConfig.mtp` support; all hook-bearing rounds retain current conservative plain behavior.

- [ ] **Step 1: Add `mistral5/03-embedded-mtp` with `gh stack add`.**
- [ ] **Step 2: Add RED Mistral serial/speculative parity tests.** Include actual multi-token native returns, tools, stop-before/after, parser errors, RNG, reserve/resume, cancellation, presence, and payload replay.
- [ ] **Step 3: Implement the smallest generic correction exposed by tests.** Do not add cooperative hook behavior in this PR.
- [ ] **Step 4: Run portable gates and real Mini MTP on M6; require at least one block longer than one token.**
- [ ] **Step 5: Commit `feat: enable Mistral 5 embedded MTP`, review, and record native evidence.**

### Task 4: PR 4 memory and SSD-streaming options

**Files:**
- Modify: `_native/{protocol,api,modelcheck,fake}.py`, `engine/session.py`, `agent_{cli,composition}.py`, `pax_launcher.py`, `raw.py`, `cli.py`
- Test: native open/forwarding, model inspection, raw/agent/Pax CLI tests

**Interfaces:**
- Produces immutable `EngineConfig` fields `vision_path`, `prefill_chunk`, `ssd_streaming`, `ssd_streaming_cold`, `ssd_cache_experts`, `ssd_cache_bytes`, `ssd_full_layers: int | None`, and `ssd_preload_experts`.
- Produces matching generic `EngineOpenOptions` and `ds4py.open` keyword arguments; `ssd_full_layers=None` clears native `ssd_streaming_full_layers_set`, while explicit zero sets the flag and value zero. Other zero values retain their documented native meanings.

- [ ] **Step 1: Add `mistral5/04-memory-options` with `gh stack add`.**
- [ ] **Step 2: Write RED forwarding and validation tests.** Assert child and parent receive identical options, explicit zeros survive, omitted versus explicit-zero `ssd_full_layers` sets the native flag correctly, invalid dependencies fail before open, and no duplicate Satyrn-specific CLI is needed.
- [ ] **Step 3: Implement config/native/CLI forwarding and docs.** Preserve path lifetimes in retained ctypes options.
- [ ] **Step 4: Run gates plus synthetic Mini resident/SSD and embedded/sidecar vision-open checks on M6.**
- [ ] **Step 5: Commit `feat: expose Mistral 5 memory options`, review, and record evidence.**

### Task 5: PR 5 vision core

**Files:**
- Create: `src/ds4py/_native/vision.py`, `src/ds4py/engine/vision.py`
- Modify: `_native/{bindings,structs,protocol,api,fake}.py`, `engine/{chat,session,worker,plan,compaction,native_restore,sysprompt,transcript,history,rebind}.py`, `message_rendering.py`, `binding.py`, `binding_plan.py`, `compaction_commit.py`
- Test: create `tests/native/test_vision.py`, `tests/engine/test_vision_state.py`

**Interfaces:**
- Produces owning `NativeVisionEmbedding`, immutable `VisionSpan` snapshots, ordered `VisionImage(data: bytes, media_type: str)` / `ChatPart = str | VisionImage`, and `EngineHandle.encode_vision(data: bytes | Path) -> NativeVisionEmbedding`.
- Produces `append_user`/`append_message` accepting `str | Sequence[ChatPart]` while retaining the legacy signature for text callers; sequence order maps exactly to native `text_parts` and images.
- Produces multimodal append/sync methods returning tokens plus spans. `TranscriptReplacement` and `SyncJob` carry the same immutable `vision_spans: tuple[VisionSpan, ...]`; binding plans, compaction replacement, rebind rollback, and native restore propagate them. `Session.file_payloads_supported()` is false whenever image state exists.

- [ ] **Step 1: Add `mistral5/05-vision-core` with `gh stack add`.**
- [ ] **Step 2: Write RED ctypes ownership tests.** Pin exact struct layouts, successful transfer, rollback at every image index, encode/sync errors, close/reset, and non-finite native output.
- [ ] **Step 3: Implement native wrappers and session-owned spans.** Retain all arrays/text buffers through native calls and enforce single ownership.
- [ ] **Step 4: Write RED multimodal transaction tests.** Cover ordered text/images through the public `ChatPart` API, append suffix, rebuild, rewind, summary before/after images, binder/compaction replacement, failed replacement rollback, direct payload/checkpoint calls, `_sync_chat`, and cancellation.
- [ ] **Step 5: Implement multimodal sync and replay-only planning.** Carry spans through `TranscriptReplacement`, binding plans, rebind and restore. Public image-state `checkpoint()` and `CheckpointJob` raise `CheckpointError`; internal system-prefix checkpoint creation skips reuse instead of failing chat start. Image-state `save_payload`, `load_payload`, and staging raise `VisionUnsupported`; `plan()` never selects native restore; summary and system-prefix paths bypass native snapshots/payloads.
- [ ] **Step 6: Run gates and M6 synthetic Mini image parity, including two images and reversed order.**
- [ ] **Step 7: Commit `feat: add Mistral 5 vision core`, review, and record ownership/native evidence.**

### Task 6: PR 6 vision agent and persistence

**Files:**
- Create: `src/ds4py/capabilities/vision.py`
- Modify: `binding_provenance.py`, `message_rendering.py`, `runtime{,_persistence,_restore}.py`, `agent.py`, `pax_plugin.py`, `context_paging/tools.py`
- Test: agent/Pax media, restore, compaction, and context-paging tests

**Interfaces:**
- Consumes Task 5 multimodal session API.
- Produces workspace-scoped `view_image`, media-boundary decoding, payload-less image saves, and `read_context_output(mode="image")` for vision-capable engines.

- [ ] **Step 1: Add `mistral5/06-vision-agent-persistence` with `gh stack add`.**
- [ ] **Step 2: Write RED media-boundary tests.** Cover BinaryImage/BinaryContent/media-backed ImageUrl, bad MIME/size/path, no implicit network fetch, image tool returns, and old non-vision errors.
- [ ] **Step 3: Implement `view_image` and stock/Pax message rendering.** Preserve workspace/read-only policy and Pax cancellation repair.
- [ ] **Step 4: Write RED save/switch/fork/replay tests.** Assert media bytes survive, `payload_bytes=0`, stale KV is removed, native payload/checkpoint load count is zero, and text-only saves still use KV.
- [ ] **Step 5: Implement media persistence and context-paging image recovery.** Return real image tool results; retain the existing error for non-vision models.
- [ ] **Step 6: Run full gates and M6 stock/Pax save/compaction/recovery acceptance, including basic embedded MTP after image prefill.**
- [ ] **Step 7: Commit `feat: support Mistral 5 vision sessions`, review, and record evidence.**

### Task 7: PR 7 tensor parallel

**Files:**
- Create: `src/ds4py/_native/tp.py`, `src/ds4py/tp_worker.py`
- Modify: `abi/{pins,build,probe}.py`, `_native/{bindings,structs,protocol,api}.py`, `agent_{cli,composition}.py`, `cli.py`, `raw.py`
- Test: create `tests/native/test_tp.py`, `tests/agent/test_tp_options.py`, process-level live tests

**Interfaces:**
- Produces `TpConfig`, exact `TpIdentity`, leader-owned native transport, and `python -m ds4py.tp_worker`/CLI worker entry.
- Consumes Task 4 engine inspection/config serialization and Task 5 multimodal sync.

- [ ] **Step 1: Add `mistral5/07-tensor-parallel` with `gh stack add`.**
- [ ] **Step 2: Write RED identity, lifecycle, and option tests.** Include model/quant/ctx mismatch, explicit TCP/RDMA validation, SSD/MTP/CPU rejection, partial bind failure, close ordering, and an old-FORK ABI build proving missing `ds4_tp.h` remains supported.
- [ ] **Step 3: Implement leader transport ownership and dedicated worker loop.** Keep `ds4_tp.h` hashes optional and `TpIdentity` in a TP-only probe set rather than global v1/v2 structs; old FORK requires neither the header nor TP symbols. Bind before session creation; close session→STOP→engine/unbind→transport.
- [ ] **Step 4: Add process-level cancellation and mismatch tests.** Prove no rank is abandoned after peer failure or SIGINT.
- [ ] **Step 5: Run gates and same-host M6 TCP Mini one-rank/two-rank text, multimodal, rebuild, and shutdown acceptance; record RDMA separately.**
- [ ] **Step 6: Commit `feat: support Mistral 5 tensor parallel`, review, and record evidence.**

### Task 8: PR 8 cooperative Mistral MTP — blocked until Qwen4 merges

**Files:**
- Modify after rebase: `engine/{decode,logits,session}.py`, cooperative tests and specs
- Test: `tests/engine/test_speculative_step.py`, Mistral cooperative integration tests

**Interfaces:**
- Consumes merged Qwen4 ds4-py PR #73 and Satyrn PR #72 behavior.
- Produces family-generic cooperative speculation without forking Qwen4 policy.

- [ ] **Step 1: Confirm both Qwen4 PRs are merged; rebase the whole Mistral stack and add `mistral5/08-cooperative-mtp`.** If not merged, stop this task and continue no dependent code.
- [ ] **Step 2: Port Qwen4 cooperative tests to Mistral RED cases.** Cover think→reply, first-write suppression, block opening think, predicate failure before/after commit, serial transcript/parser/RNG parity, save/restore, opaque/mixed-hook fallback, presence, cancellation, and poisoning.
- [ ] **Step 3: Generalize the merged cooperative predicate by family marker/capability.** Keep opaque hooks and raw rounds plain; use the existing single policy authority and rewind/replay path.
- [ ] **Step 4: Run Qwen4 and Mistral native parity on M6/suitable hardware, proving plain calls where required and multi-token blocks outside think.**
- [ ] **Step 5: Commit `feat: combine Mistral 5 MTP with cooperative hooks`, review, and record evidence.**

## Final Stack Gate

- [ ] Run `gh stack view` and verify eight distinct PRs in the specified order.
- [ ] Re-run every lower-layer gate after the final rebase; ensure each PR's Evidence head equals its current head.
- [ ] Record full Nano, Flash SSD, CUDA, ROCm, and RDMA gates separately as passed or `not run` with the missing hardware/model input.
