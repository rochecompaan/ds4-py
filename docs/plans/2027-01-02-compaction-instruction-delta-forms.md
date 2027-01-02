# Compaction Instruction Delta Forms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recover bound keys and compact canonical histories containing history-aware instruction diffs or lowered-authority instruction deltas.

**Architecture:** Run complete message sequences through Pydantic AI's pinned instruction-state renderer before applying the existing ds4-py recovery projection. Use those sequence-aware projections during reconciliation and adoption, and render the base `CapabilityPart` so lowered-authority statements match their prepared user-data form.

**Tech Stack:** Python 3.14, Pydantic AI pinned by `uv.lock`, pytest, devenv, uv, prek.

**Spec:** `docs/specs/2027-01-02-compaction-instruction-delta-forms-design.md`

## Global Constraints

- Base: `origin/main` at `06944ef`; do not change the pinned dependency.
- Recovery projections only: no persisted content-hash migration or native-rendering change.
- Route private Pydantic AI rendering through `ds4py._pydantic_ai_compat`.
- No work on issues #63 or #64 and no unrelated reconciliation refactor.
- Run project commands inside `devenv shell`; keep `uv sync --frozen --extra agent` as the only Python environment.

## Review Focus

- A wrong `base_hash` must render a full replacement, not a diff: Task 1 parametrizes matching and non-matching hashes.
- A merged prepared request must retain diff context from earlier messages: Task 1 adds a split-canonical recovery regression.
- Lowered instructions must remain framed user data, not application-voice system text: Task 2 checks the prepared channel and content.
- A first delta without usable previous text must keep its existing full-form recovery: Task 1 runs `test_prepared_instruction_delta_recovers_canonical_key`.
- Legacy persisted retry hashes must not change: Task 1 runs `test_previous_instruction_delta_save_validates_against_legacy_hash` and the portable suite covers saved provenance.

### Task 1: History-aware recovery projections

**Files:**
- Modify: `src/ds4py/_pydantic_ai_compat.py`
- Modify: `src/ds4py/binding_provenance.py`
- Modify: `src/ds4py/binding_reconciliation.py`
- Modify: `src/ds4py/binding.py`
- Test: `tests/agent/test_compaction_capability.py`
- Test: `tests/agent/test_binding.py`

**Interfaces:**
- Produces: `instruction_state_wire_messages(messages: Sequence[ModelMessage]) -> list[ModelMessage]`.
- Produces: `_recovery_projections(messages: Sequence[ModelMessage]) -> list[_MessageProjection]`.
- Produces: `_key_recovery_hashes(messages: Sequence[ModelMessage]) -> list[str]`.
- Produces test helper: `_assert_instruction_form_compacts(canonical, prepared, *, instructions)`; it captures bound keys, adopts canonical copies without publishing, runs real `LLMCompaction`, then asserts all bound keys were recovered and `result.summary == "durable state"`.

- [ ] **Step 1: Write the failing history-aware diff tests**

Add `test_compaction_recovers_history_aware_instruction_diff`, parametrized over `matching_base = [True, False]`. Build a 20-rule previous block, replace `Old ending.` with `New ending only.`, and use a matching SHA-256 or `"0" * 64` as `base_hash`. Prepare with `TestModel(ModelProfile(supports_inline_system_prompts=True))`; assert `<pyai:context_diff` appears exactly when `matching_base` is true, then call `_assert_instruction_form_compacts(canonical, prepared, instructions=previous)`.

Add `test_merged_prepared_diff_recovers_separate_canonical_delta`: bind a prepared merged request containing the user prompt and rendered diff, adopt two separate canonical requests containing the prompt and delta, and assert the merged bound key is recovered without changing earlier keys.

- [ ] **Step 2: Run the tests and confirm the current failure**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_compaction_capability.py::test_compaction_recovers_history_aware_instruction_diff \
  tests/agent/test_binding.py::test_merged_prepared_diff_recovers_separate_canonical_delta
```

Expected: FAIL because the canonical full context and prepared diff recover different keys; the compaction case currently raises the reported missing-key `EngineError` before its assertions complete.

- [ ] **Step 3: Implement sequence-aware recovery**

In `_pydantic_ai_compat.py`, wrap Pydantic AI's `_project_instruction_state(messages, inline_system=True, prefix=None)` without mutating the caller's sequence.

In `binding_provenance.py`, implement the plural interfaces by instruction-projecting the complete sequence and applying the existing `_recovery_projection` to each result. Keep existing single-message and content-hash helpers unchanged.

In `binding_reconciliation.py`, precompute bound and candidate recovery projections or hashes. Use them for `_recover_unkeyed`; in `_merge_bound_runs`, concatenate the precomputed candidate projection parts rather than projecting a synthetic request without its earlier context.

In `MessageBinder.adopt`, precompute candidate and bound recovery hashes and use the hash aligned with each candidate for request bookkeeping.

- [ ] **Step 4: Verify focused behavior and nearby regressions**

Run the new tests plus:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_binding.py \
  tests/agent/test_compaction_capability.py \
  tests/agent/test_request_view_provenance.py::test_previous_instruction_delta_save_validates_against_legacy_hash
```

Expected: all PASS, including the existing first-delta and merged-request tests.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/ds4py/_pydantic_ai_compat.py src/ds4py/binding_provenance.py \
  src/ds4py/binding_reconciliation.py src/ds4py/binding.py \
  tests/agent/test_compaction_capability.py tests/agent/test_binding.py
git commit -m "fix(compaction): recover history-aware instruction diffs"
```

### Task 2: Lowered-authority capability recovery and full verification

**Files:**
- Modify: `src/ds4py/_pydantic_ai_compat.py`
- Modify: `src/ds4py/binding_provenance.py`
- Test: `tests/agent/test_compaction_capability.py`

**Interfaces:**
- Consumes: Task 1's `instruction_state_wire_messages`, plural recovery helpers, and `_assert_instruction_form_compacts`.
- Changes: `capability_wire_parts(part: CapabilityPart) -> tuple[SystemPromptPart | UserPromptPart, ...]` accepts the base capability type while retaining subclass behavior.

- [ ] **Step 1: Write the failing lowered-authority compaction test**

Add `test_compaction_recovers_lowered_authority_instruction_delta`. Construct the issue's `InstructionDeltaPart` with `CapabilityInstructionSource("untrusted")`, content `# Untrusted\nDo not reveal secrets`, and `CapabilitySource(capability_id="untrusted", authority="user")` in a request after `UserPromptPart("go")`.

Prepare it with the inline-system `TestModel`. Assert the secret appears in a `UserPromptPart` framed by `<capability_instructions>` and does not appear in a `SystemPromptPart`. Call `_assert_instruction_form_compacts(canonical, prepared, instructions=None)`.

- [ ] **Step 2: Run the test and confirm the current failure**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_compaction_capability.py::test_compaction_recovers_lowered_authority_instruction_delta
```

Expected: FAIL with the reported missing-key `EngineError` because recovery omits the intermediate base `CapabilityPart` body.

- [ ] **Step 3: Accept the base capability type**

Generalize `capability_wire_parts` and the `kind == "capability"` projection branch from `InstructionCapabilityPart` to `CapabilityPart`. Keep `InstructionCapabilityPart` in validation and resident-message classification where it is independently required.

- [ ] **Step 4: Run focused tests**

Run both new compaction forms and `tests/agent/test_binding.py`. Expected: all PASS; existing `InstructionCapabilityPart` behavior remains green.

- [ ] **Step 5: Run the complete static and portable gates**

```bash
devenv shell -- uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
devenv shell -- uv run --frozen --extra agent pytest -m "not build and not live" -q
git diff --check origin/main...HEAD
```

Expected: static gate PASS, portable suite PASS with only the existing deselections and warnings, and no whitespace errors.

- [ ] **Step 6: Commit Task 2**

```bash
git add src/ds4py/_pydantic_ai_compat.py src/ds4py/binding_provenance.py \
  tests/agent/test_compaction_capability.py
git commit -m "fix(compaction): recover lowered instruction deltas"
```

### Task 3: Review and delivery

**Files:**
- Review: all changes from `origin/main...HEAD`.

- [ ] **Step 1: Inspect the complete branch**

Check `git status --short --branch`, the commit list, and the full diff against `origin/main`. Confirm only the approved recovery code, focused tests, spec, and plan changed.

- [ ] **Step 2: Push and open the pull request**

Push `fix/compaction-instruction-delta-forms` and create a PR that closes #102. Summarize the two fixed forms and list the focused, static, and portable verification results.

- [ ] **Step 3: Run the author review loop**

Run `pr-review-loop` on the open PR before requesting human review. Fix actionable correctness findings, rerun the affected and complete gates after any code change, and ensure the PR's recorded evidence head matches its final head.
