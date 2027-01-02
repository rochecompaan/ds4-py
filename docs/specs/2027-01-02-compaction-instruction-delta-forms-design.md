# Compaction recovery for instruction delta forms

## Intent

Issue #102: recover the same bound message key for canonical instruction deltas and the forms Pydantic AI prepares for the model. A second delta with a matching `base_hash` and a lowered-authority delta must both survive compaction instead of raising `EngineError: compaction history does not cover the bound transcript`.

## Goals

- Project canonical and prepared instruction histories to the same key-recovery value, including `<pyai:context_diff>` and framed lowered-authority capability data.
- Recover canonical keys before compaction for both forms.
- Let compaction plan and complete for histories containing either form.
- Add focused regressions and pass the existing static and portable test gates.

## Non-goals and anti-goals

- Do not migrate the persisted content-hash format or rewrite native rendering.
- Do not change rolling-context or general instruction-delta behavior covered by issues #63 and #64.
- Do not duplicate Pydantic AI's instruction-window, loaded-capability, or diff-selection rules in ds4-py.
- Do not broaden the fix into a Pydantic AI upgrade or an unrelated reconciliation refactor.

## Constraints

- Base the change on `origin/main` at `06944ef`, which includes PR #101.
- Keep the pinned Pydantic AI dependency and route its private instruction-rendering API through `ds4py._pydantic_ai_compat`.
- Preserve existing legacy-retry and content-hash behavior. The change applies to key-recovery projections only.
- Keep existing behavior for all non-instruction request parts.

## Approaches

### Chosen: reuse Pydantic AI's instruction-state projection

Add a compatibility wrapper for the pinned `_project_instruction_state` renderer with `inline_system=True` and no request-prefix override. Project complete bound and candidate message sequences through that renderer before calculating their existing recovery projections. This gives recovery the same prior instruction text, baseline windows, loaded-capability state, compaction windows, and lowered-authority conversion as model preparation.

Extend capability projection and its compatibility wrapper from `InstructionCapabilityPart` to the base `CapabilityPart`, because the instruction renderer uses the base type for lowered-authority statements.

Use sequence-aware recovery hashes in one-to-one recovery and binder adoption. For merged-request matching, concatenate the already projected parts of consecutive candidates so each message retains its original history context.

### Rejected: track previous instruction text in ds4-py

Passing a previous string into `_projection` would address the simple diff case, but ds4-py would then need to reproduce instruction baselines, loaded blocks, withdrawals, lowered authority, and compaction windows. That creates a second state machine that can drift from Pydantic AI.

### Rejected: special-case only the reproduction

Matching a single delta against a nearby baseline would be smaller, but it would not cover loaded capabilities or lowered-authority forms and would leave merged-request recovery inconsistent.

## Implementation design

- Add a compat helper that returns instruction-state-projected copies of a message sequence.
- Add plural recovery-projection and recovery-hash helpers in `binding_provenance.py`; keep the existing single-message helpers for non-history callers.
- Use the plural helpers in `binding_reconciliation.py` for unkeyed recovery and merged-run comparison.
- Precompute candidate and bound recovery hashes in `MessageBinder.adopt` for request bookkeeping.
- Render any `CapabilityPart` through `render_capability_part` in recovery projection, retaining current behavior for `InstructionCapabilityPart` subclasses.
- Add regressions that first prove canonical and prepared projections differ before the fix, then prove key recovery and successful compaction after it. Cover both a matching-`base_hash` diff and a lowered-authority delta without model weights.

## Verification

Run the focused binding and compaction tests, the complete `prek` static gate, and the portable pytest suite. The clean baseline passed 3,543 tests with 19 deselected.

## Builder decisions

The builder may choose exact helper names and test placement to minimize duplication, provided the design remains sequence-aware, recovery-only, and based on Pydantic AI's own rendering rules. No product decisions remain open.
