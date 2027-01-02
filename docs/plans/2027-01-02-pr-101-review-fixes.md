# PR 101 Review Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Address the four human review comments on PR 101 without changing the requested compaction-recovery behavior.

**Architecture:** Share one recovery projection for all key recovery and one framework-compatible capability-to-wire conversion for rendering and hashing. Move split, merged, and one-to-one request recovery into `binding_reconciliation.py`, called by both adoption and transition planning. Keep planning copies isolated from publication targets.

**Tech Stack:** Python 3.14, Pydantic AI Harness, pytest, Ruff, ty, devenv, uv.

**Spec:** PR 101 review comments [recovery hash](https://github.com/satyrn-ai/ds4-py/pull/101#discussion_r5110600010), [capability conversion](https://github.com/satyrn-ai/ds4-py/pull/101#discussion_r5110609689), [request reconciliation](https://github.com/satyrn-ai/ds4-py/pull/101#discussion_r5110616087), and [resident classification](https://github.com/satyrn-ai/ds4-py/pull/101#discussion_r5110626970).

## Global Constraints

- Preserve canonical request parts and existing ambiguity handling.
- Prove each behavioral fix with a focused test that fails before the fix.
- Do not mutate source messages during projection or before plan publication.
- Run the complete static gate and portable regression suite before pushing.

## Review Focus

- A changed cleared-results count must survive adoption in both content and part metadata; Task 1 extends the real `plan_tail()` regression.
- A user-sourced instruction capability must recover through the real prepared-message and binder path; Task 2 parameterizes the existing loop-nudge regression.
- Repeated unkeyed messages must remain ambiguous when counts disagree; Task 4 retains the existing runtime regression.
- Request-scoped capabilities must remain pageable while conversation-scoped capabilities remain resident; Task 3 tests both scopes.
- A merged bound request and separate canonical requests must produce an unchanged transition rather than a rewrite; Task 4 adds planner coverage.

---

### Task 1: Unify recovery hashes

**Files:**
- Modify: `src/ds4py/binding_provenance.py`
- Modify: `src/ds4py/binding.py`
- Test: `tests/agent/test_binding.py`

**Interfaces:**
- Produces: `_key_recovery_hash(message: ModelMessage) -> str` as the digest of `_recovery_projection(message)`.
- Removes: `_unkeyed_recovery_hash`; all recovery callers use `_key_recovery_hash` or `_recovery_projection`.

- [ ] **Step 1: Extend the cleared-results regression**

Parameterize `test_bound_merged_request_recovers_changed_cleared_results_count` over marked and unmarked candidate compaction parts. Assert that the adopted part contains 38 in its text and, when marked, 38 in its metadata rather than the bound value 37.

- [ ] **Step 2: Verify the test fails for stale adopted content**

Run: `uv run --frozen --extra agent pytest tests/agent/test_binding.py::test_bound_merged_request_recovers_changed_cleared_results_count -q`
Expected: FAIL because adoption restores the bound 37-result part.

- [ ] **Step 3: Use one recovery policy**

Implement `_key_recovery_hash()` with `_digest(_recovery_projection(message))`, delete `_unkeyed_recovery_hash()`, and update recovery imports and callers.

- [ ] **Step 4: Verify the focused regression and neighboring recovery tests**

Run the changed test plus `test_cleared_tool_results_note_recovery_stays_bound_for_compaction` and `test_prepared_goal_retry_feedback_recovers_canonical_key`.
Expected: PASS.

- [ ] **Step 5: Commit**

`fix(provenance): keep changed cleared results during adoption`

### Task 2: Share framework-compatible capability conversion

**Files:**
- Modify: `src/ds4py/_pydantic_ai_compat.py`
- Modify: `src/ds4py/message_rendering.py`
- Modify: `src/ds4py/binding_provenance.py`
- Test: `tests/agent/test_binding.py`

**Interfaces:**
- Produces: `capability_wire_parts(part: InstructionCapabilityPart) -> tuple[SystemPromptPart | UserPromptPart, ...]`, backed by Pydantic AI's `render_capability_part()`.
- Consumes: the same wire parts in `MessageRenderer.request_segments()` and `_projection()`.

- [ ] **Step 1: Add a user-source adoption case**

Parameterize `test_merged_nudges_after_instruction_baseline_recover_for_compaction` with operator and user sources. Keep the existing key-recovery, typed-part, and snapshot assertions unchanged for both sources.

- [ ] **Step 2: Verify the user-source case fails**

Run the parameterized test.
Expected: the user-source case fails to recover the prepared bound key because canonical and prepared capability projections differ.

- [ ] **Step 3: Convert once and consume the conversion twice**

Add `capability_wire_parts()` beside `retry_feedback_wire_parts()`. Render each returned system or user part through the existing renderer helpers, and project the same returned parts through the existing request-part projection path.

- [ ] **Step 4: Verify capability recovery and rendering parity**

Run the parameterized nudge test and `test_request_compaction_part_projects_and_renders_like_prepared_history`.
Expected: PASS.

- [ ] **Step 5: Commit**

`fix(compaction): honor capability source during recovery`

### Task 3: Classify capability residency by scope

**Files:**
- Modify: `src/ds4py/binding_provenance.py`
- Test: `tests/context_paging/test_history.py`

**Interfaces:**
- Consumes: `InstructionCapabilityPart.scope`.
- Produces: resident classification for conversation-scoped capabilities and ordinary user-history classification for request-scoped capabilities.

- [ ] **Step 1: Write the two-scope history test**

Add a parameterized `project_history()` test using an `InstructionCapabilityPart` with conversation and request scopes. Assert resident messages and public items for conversation scope, and a `UserHistoryItem` with no resident message for request scope.

- [ ] **Step 2: Verify both current classifications are wrong for the new contract**

Run the new test.
Expected: the conversation case is not resident; the request case documents the non-resident branch that the implementation must preserve.

- [ ] **Step 3: Extend the resident predicate narrowly**

Recognize `InstructionCapabilityPart` only when `part.scope == "conversation"`; leave request-scoped parts outside the resident predicate.

- [ ] **Step 4: Run focused history tests**

Run the new test and the existing resident instruction test.
Expected: PASS.

- [ ] **Step 5: Commit**

`fix(paging): keep conversation capabilities resident`

### Task 4: Consolidate request reconciliation

**Files:**
- Create: `src/ds4py/binding_reconciliation.py`
- Modify: `src/ds4py/binding.py`
- Modify: `src/ds4py/binding_plan.py`
- Modify: `src/ds4py/binding_provenance.py`
- Test: `tests/agent/test_binding.py`
- Test: `tests/agent/test_binding_projection.py`
- Test: `tests/agent/test_runtime.py` (existing regression only)

**Interfaces:**
- Produces: `reconcile_requests(bound_messages: Sequence[ModelMessage], records: Sequence[BoundMessage], candidates: list[ModelMessage], *, assign_keys: bool = True) -> list[ModelMessage]`.
- Consumes: the same function in `MessageBinder.adopt()`, `MessageBinder.canonicalize()`, and `plan_transition()`.
- Removes: the standalone merge coalescer, `MessageBinder._recover_unkeyed()`, and positional recovery from `keyed_messages()`.

- [ ] **Step 1: Add the failing merged-transition test**

Prepare a binder with one merged request, then plan a transition from separate canonical requests with equal projected parts. Assert an unchanged transition, one reconciled message, and recovery of the bound key. Move the existing coalescer tests to the new public reconciliation boundary without weakening their assertions.

- [ ] **Step 2: Verify the planner test fails**

Run the new planner test.
Expected: FAIL with a rewrite because the positional key rule cannot reconcile separate candidates with one merged bound request.

- [ ] **Step 3: Move all reconciliation rules into one owner**

Implement exact unique split recovery, projected merged-run recovery, and count-based one-to-one key recovery in `binding_reconciliation.py`. Preserve canonical parts, stale-key removal, equal-size missing-key checks, and ambiguity counts. When `assign_keys=False`, perform structural reconciliation only so projection targets remain unmutated; planning copies use the default key recovery.

Call the function from adoption, canonicalization, and transition planning. Reduce `keyed_messages()` to content hashing and new-key assignment after reconciliation.

- [ ] **Step 4: Verify all reconciliation shapes**

Run the moved merge tests, canonicalization tests, merged-transition test, unchanged-processed-prefix test, and `test_adopt_recovers_repeated_unkeyed_prompts_only_when_counts_agree`.
Expected: PASS, including both ambiguity cases.

- [ ] **Step 5: Commit**

`refactor(binding): share request reconciliation`

### Task 5: Verify, push, and review

**Files:**
- Modify only files needed to correct verification failures within the four requested fixes.

- [ ] **Step 1: Run the complete static gate**

Run: `uv run --frozen --extra agent prek run --all-files --show-diff-on-failure`
Expected: all hooks pass.

- [ ] **Step 2: Run the portable regression suite**

Run: `HOME=/tmp/ds4-quality-empty-home uv run --frozen --extra agent pytest -m "not build and not live" -q`
Expected: all portable tests pass.

- [ ] **Step 3: Push the PR branch**

Confirm the remote branch still points at the PR's reviewed head, then push all fix commits to `fix/compaction-instruction-baseline`.

- [ ] **Step 4: Run pr-review-loop**

Use fresh reviewers under the project review routing, publish each full report, fix or record every finding, and update the PR's Review evidence with the final evidence head and validation results.
