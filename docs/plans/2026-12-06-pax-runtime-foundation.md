# Pax Runtime Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract the spike's dependency, binding, compaction, and hosted-runtime changes into a clean production branch without shipping spike launchers or probes.

**Architecture:** Keep Pydantic AI's agent loop above `DS4Model`, and keep `AgentRuntime` as the owner of native messages, KV provenance, persistence, cancellation, and compaction. Add a hosted capability wrapper so an external host such as Pax can drive the same runtime with one recorder and an explicit conversation-adoption contract.

**Tech Stack:** Python 3.14, devenv, uv, pytest, Pydantic AI 2.79.0, Pydantic AI Harness 0.79.0, Pax 0.79.0.

**Spec:** `docs/specs/2026-12-05-pax-integration-design.md`

## Global Constraints

- Keep the existing devenv + uv environment canonical; do not install another Python environment or hook runner.
- Pin `pydantic-ai-harness[cli]==0.79.0` and `pydantic-ai-pax==0.79.0`; lock the matching Pydantic AI 2.79.0 release.
- Use `TypeIs`, not `TypeGuard`; keep legacy Pydantic AI dynamics inside `src/ds4py/_pydantic_ai_compat.py`.
- Reuse native KV only when the host messages exactly match the native save provenance; otherwise retain host messages and force a fresh render/prefill.
- Use exactly one Harness `StepPersistence` recorder per run and host store.
- Reject unadopted or concurrent host runs before they can mutate native state.
- Keep the hosted adapter in `runtime.py` for this extraction because it shares private lifecycle state; do not combine this behavioral PR with a runtime-module refactor.
- Do not include `spikes/`, workshop scripts, or a production launcher in this foundation PR.
- This plan is CPU-only. Do not load a model into the GPU or run native CUDA tests without coordinating with the satyrn-agent peer first.
- Keep mechanical dependency/API migration commits separate from behavioral provenance fixes.

## Review Focus

- Legacy serialized `retry-prompt` histories must still restore after the 2.79 upgrade: Task 1 runs the migrated legacy-part binding and history tests.
- `RetryFeedbackPart` has no tool call ID and must remain attached to the preceding response, never become a user message or an orphan: Task 1 adds `test_tail_compaction_retains_response_for_output_retry_feedback`, `test_retry_feedback_stays_with_preceding_response_and_out_of_public_user_history`, and `test_orphaned_retry_feedback_is_rejected`.
- An unadopted background host run must fail before native writes and leave the parent's save untouched: Task 2 adds `test_hosted_run_rejects_unadopted_conversation_before_native_write`.
- Direct outer-task cancellation and `runtime.cancel()` must both stop native work, drain the activity, and clear cancellation state: Task 2 adds the registered/unregistered and direct/runtime cancellation test variants.
- Missing, stale, empty, or divergent host history must preserve the host head while resetting native reuse: Task 2 adds the empty, saved, missing/stale, and unadopted conversation tests.

---

### Task 1: Pydantic AI 2.79 Compatibility and Retry Provenance

**Files:**
- Modify: `pyproject.toml`, `uv.lock`
- Create: `src/ds4py/_pydantic_ai_compat.py`
- Modify mechanical compatibility: `src/ds4py/capabilities/file_system.py`, `src/ds4py/capabilities/pi_profile.py`, `src/ds4py/capabilities/system_notes.py`, `src/ds4py/capabilities/tool_errors.py`, `src/ds4py/context_paging/public_history.py`, `src/ds4py/context_paging/stats.py`
- Modify retry/provenance behavior: `src/ds4py/binding.py`, `src/ds4py/binding_plan.py`, `src/ds4py/binding_projection.py`, `src/ds4py/binding_provenance.py`, `src/ds4py/capabilities/compaction_tail.py`, `src/ds4py/context_paging/history.py`, `src/ds4py/engine/history.py`, `src/ds4py/engine/transcript.py`, `src/ds4py/message_rendering.py`
- Modify tests: `tests/agent/_helpers.py`, `tests/agent/test_agent_factory.py`, `tests/agent/test_binding.py`, `tests/agent/test_binding_rewrite.py`, `tests/agent/test_compaction_capability.py`, `tests/agent/test_file_system.py`, `tests/agent/test_noninteractive.py`, `tests/agent/test_pi_profile.py`, `tests/agent/test_request_view_provenance.py`, `tests/agent/test_tui_interruption.py`, `tests/context_paging/test_history.py`, `tests/context_paging/test_public_history.py`

**Interfaces:**
- Consumes: Existing `MessageBinder`, native transcript provenance, history projection, and tail-compaction APIs.
- Produces: `is_legacy_retry_prompt(value: object) -> TypeIs[LegacyRetryPromptPart]`, `is_framework_feedback(value: object) -> TypeIs[ToolReturnPart | RetryFeedbackPart | LegacyRetryPromptPart]`, and `legacy_retry_prompt(...) -> ModelRequestPart` for legacy fixtures and migration boundaries.

- [ ] **Step 1: Apply the dependency and existing-test migration, then watch the old implementation fail**

Update the two agent dependency pins, regenerate `uv.lock` with `uv lock`, and apply only the spike's existing-test migrations: composed repository instructions, one-based read offsets, `ToolReturnPart.outcome == "retried"`, and legacy retry fixtures. Do not copy spike-only lint configuration.

Run:

```bash
devenv shell -- uv sync --frozen --extra agent
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_agent_factory.py tests/agent/test_file_system.py \
  tests/agent/test_pi_profile.py tests/agent/test_binding.py
```

Expected: FAIL on the old filesystem import/offset and retry APIs, or on the not-yet-created compatibility boundary. The failures must come from the intended 0.79 migration, not test syntax errors.

- [ ] **Step 2: Implement the mechanical 0.79 API migration**

Add the three compatibility functions above, migrate `FileSystem` to `pydantic_ai_harness.file_system`, enforce one-based Pi read offsets, and replace direct `RetryPromptPart` construction/classification with the compatibility boundary. Preserve existing behavior at this step; do not yet add the new retry-feedback grouping or provenance rules.

Run the Step 1 command again, then:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_noninteractive.py tests/agent/test_tui_interruption.py \
  tests/context_paging/test_public_history.py
```

Expected: PASS for all focused migrated tests.

- [ ] **Step 3: Commit the mechanical migration separately**

```bash
git add pyproject.toml uv.lock src tests
git commit -m "build(agent): upgrade Harness and Pax to 0.79"
```

- [ ] **Step 4: Add the retry/provenance regression tests and watch them fail**

Port these tests from the spike without their implementation changes:

```python
# Two variants: unchanged parts reuse records; changed part metadata rewrites only that range.
def test_adopt_writes_request_bookkeeping_only_for_changed_parts(...): ...

def test_tool_retry_outcome_incremental_render_matches_fresh_render() -> None: ...
def test_tail_compaction_retains_response_for_output_retry_feedback(...) -> None: ...
def test_retry_feedback_content_changes_public_hash() -> None: ...
def test_tool_return_retry_outcome_changes_hash_without_affecting_ordinary_outcomes() -> None: ...
def test_retry_feedback_stays_with_preceding_response_and_out_of_public_user_history() -> None: ...
def test_orphaned_retry_feedback_is_rejected() -> None: ...
```

Run each new test through pytest and record its failure. Expected: every new test fails because current code skips write-back, hashes incomplete retry content, drops the response needed by retry feedback, or groups feedback as a user turn.

- [ ] **Step 5: Implement retry rendering, provenance, and compaction ownership**

Apply the smallest corresponding changes in the retry/provenance files: hash complete feedback content and outcome rendering, preserve sampled metadata when framework parts change, skip native annotation only for identical request parts, classify output retry feedback as model-turn continuation, reject orphaned feedback, and keep its preceding response during tail compaction.

Run all tests named in Step 4. Expected: PASS, including both parametrized write-back cases.

- [ ] **Step 6: Run the Task 1 regression suite and commit**

```bash
devenv shell -- uv run --frozen --extra agent pytest -m "not build and not live" -q
git add src tests
git commit -m "fix(binding): preserve retry feedback provenance"
```

Expected: **3,099 passed, 17 deselected**. No GPU test is included.

### Task 2: Hosted Runtime Lifecycle and Conversation Adoption

**Files:**
- Modify: `src/ds4py/agent.py`, `src/ds4py/runtime.py`
- Modify: `tests/agent/test_agent_factory.py`, `tests/agent/test_runtime.py`
- Create: `tests/agent/test_pax_hosted.py`
- Modify: `docs/specs/2026-12-05-pax-integration-design.md`

**Interfaces:**
- Consumes: Task 1's 2.79-compatible binding and compaction behavior.
- Produces: `AgentComponents.instructions: str`; `AgentRuntime.hosted_capabilities(store: StepStore) -> list[AbstractCapability]`; `begin_hosted_turn() -> None`; `end_hosted_turn() -> None`; and `adopt_host_conversation(conversation_id: str, messages: Sequence[ModelMessage]) -> None`.

- [ ] **Step 1: Add hosted lifecycle tests and watch them fail**

Add the spike's fake-engine hosted tests, plus the `think` argument needed by their fixtures and an assertion that `AgentComponents.instructions` exposes the configured instruction text:

```python
def test_hosted_run_adopts_history_and_records_once(...) -> None: ...
def test_hosted_run_rejects_unadopted_conversation_before_native_write(...) -> None: ...
def test_hosted_image_input_preserves_ds4_vision_refusal(...) -> None: ...
def test_hosted_turn_cancel_targets_current_prompt_task(...) -> None: ...  # registered and unregistered
def test_hosted_outer_cancellation_interrupts_native_generation(...) -> None: ...  # direct and runtime.cancel
def test_adopt_empty_host_conversation_resets_native_identity(...) -> None: ...
def test_adopt_saved_host_conversation_restores_native_state(...) -> None: ...
def test_adopt_missing_or_stale_native_save_forces_fresh_render(...) -> None: ...  # both cases in one test
```

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_hosted.py
```

Expected: FAIL because hosted capabilities, host-turn registration, and conversation adoption do not exist. Also run the instruction assertion and confirm it fails before adding the field.

- [ ] **Step 2: Implement the hosted adapter and conversation-adoption contract**

Expose the configured instruction text on `AgentComponents`. Add `_HostedRun` and the public runtime methods in the Interfaces block. Route both ordinary `AgentRuntime.run()` and host-driven calls through `_run_hosted()` so status, events, native usage, terminal snapshots, failures, and exact result history share one path. Use the host-provided store with one `StepPersistence` recorder and mirror the final native-binding history through the tested Pydantic AI 2.79 compatibility seam.

Implement conversation adoption exactly as the spec states: adopt a valid same-ID save, reset native state for an empty/missing/stale/divergent head without discarding host messages, reject an unadopted non-empty run before native writes, and support cancellation of both the outer host task and native work.

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_hosted.py tests/agent/test_agent_factory.py \
  tests/agent/test_runtime.py tests/agent/test_compaction_capability.py \
  tests/agent/test_tui_interruption.py
```

Expected: PASS, including all 10 hosted test cases and existing compaction/cancellation behavior.

- [ ] **Step 3: Commit the runtime implementation**

```bash
git add src/ds4py/agent.py src/ds4py/runtime.py tests/agent
git commit -m "feat(runtime): support host-driven Pax conversations"
```

- [ ] **Step 4: Update the design status and run final verification**

Update the spec to distinguish the now-maintained hosted-runtime foundation from the still-outstanding production launcher and native live gates. Do not claim interactive or live acceptance from CPU-only tests.

Run:

```bash
devenv shell -- uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
devenv shell -- uv run --frozen --extra agent pytest -m "not build and not live" -q
devenv shell -- uv build --wheel
unzip -l dist/*.whl | grep -q 'ds4py/abi/Makefile.lib'
```

Expected: static gate PASS; **3,109 passed, 17 deselected**; wheel build and ABI Makefile check PASS.

- [ ] **Step 5: Commit the verified design update**

```bash
git add docs/specs/2026-12-05-pax-integration-design.md
git commit -m "docs(pax): record hosted runtime foundation"
```

After the plan tasks, run the required `pr-review-loop`, resolve critical/important findings with regression evidence, push `feat/pax-runtime-foundation`, and open the focused production PR. Do not merge it or change the stock TUI default.
