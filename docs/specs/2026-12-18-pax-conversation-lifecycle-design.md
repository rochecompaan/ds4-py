# Pax conversation lifecycle design

Contract rationale: [pydantic-ai#18627](https://github.com/pydantic/pydantic-ai/issues/18627)
Implementation: [pydantic-ai#18635](https://github.com/pydantic/pydantic-ai/pull/18635)

## Intent

Satyrn Agent uses ds4-py to host a native model session behind Pax. Pax owns
prompts, commands, and saved conversations. Ds4-py owns native transcript/KV
state and extension lifecycle hooks. Satyrn stores DFlash, MTP, think-budget,
and acceptance metrics in that native/session scope.

Pax 0.79.0 reports only conversation ID and title in `ConversationChanged`.
Ds4-py therefore sends title updates, new/clear, resume, and forks through one
reset-oriented adoption path. This resets Satyrn controls and metrics after
first-save/title adoption and foreground fork.

The temporary implementation will fix the Pax event contract on a fork, open
an upstream PR, and pin ds4-py to that exact commit until an official release
contains the fix.

Tracking:

- Pax contract: https://github.com/pydantic/pydantic-ai/issues/18627
- Ds4-py adoption and release cleanup:
  https://github.com/rochecompaan/ds4-py/issues/70
- Satyrn integration: https://github.com/satyrn-ai/satyrn-agent/issues/60

## Goals

- Let plugins distinguish title, new/clear, resume, full fork, and truncated
  fork without guessing from IDs, titles, or message histories.
- Make same-conversation title publication a native no-op.
- Keep new/clear and resume on reset/restore semantics.
- Retain native transcript/KV and session-scoped extension state for a full
  foreground fork under the host-assigned conversation ID.
- Rebuild native history from the retained prefix for a truncated fork while
  retaining session-scoped extension controls and metrics.
- Open a focused PR against `pydantic/pydantic-ai`.
- Return to an official Pax release after the upstream fix ships.

## Non-goals

- No runtime monkeypatch of Pax.
- No Pax dependency on DS4 or Satyrn concepts.
- No change to stock ds4-py or Satyrn frontends.
- No native inference quality or terminal-rendering claims from model-free
  tests.
- No broad Pax or ds4-py lifecycle refactor outside these operations.

## Approaches

### Runtime shim in ds4-py

Wrap the concrete Pax `Session.clear()`, `resume()`, and `fork()` methods and
track the current operation. This avoids a dependency fork but relies on host
implementation details and needs compatibility guards. It was rejected.

### Temporary Pax fork and upstream PR

Add typed operation metadata at the Pax publication boundary, test it there,
and pin ds4-py to the fork commit. This fixes the contract where the operation
is known and gives upstream a reviewable implementation. This approach was
approved.

### Infer operations downstream

Compare IDs and message histories. Empty full fork versus new and
identical-history full fork versus resume are ambiguous. This approach was
rejected.

## Pax design

Work on an upstream-PR branch in `rochecompaan/pydantic-ai`, based on
upstream `main`. Do not change package versioning on this branch.

Create a second temporary backport branch from the `v2.79.0` release tag and
cherry-pick the contract fix there. Upstream uses dynamic workspace versions,
so an ordinary branch build requests development versions of Pax, Harness, and
Pydantic AI. Add a backport-only packaging commit that removes development
version suffixes and keeps the requirements at Pax 0.79.0, Harness 0.79.0, and
Pydantic AI 2.79.0. This packaging commit never enters the upstream PR.

Add typed reason metadata to `ConversationChanged`, with values equivalent to:

```python
reason: Literal["title", "new", "resume", "fork"]
fork_kind: Literal["full", "truncated"] | None
```

Exact names can follow upstream conventions. `clear()` publishes `new`.
`fork()` publishes `fork` plus whether it retained the full history.
`resume()` publishes `resume`. First-save naming and explicit rename publish
`title`. Startup remains a separate `SessionStart` concern.

Make the publication helper require the reason at every lifecycle call site so
future paths cannot silently fall back to a guessed reason. Explicit lifecycle
operations must publish even when their ID/title tuple is unchanged, because a
same-ID clear or resume can still replace host history. Repeated title
publication remains suppressed.

Update plugin API documentation and focused Pax tests. Test first title,
new/clear, resume, empty and non-empty full forks, truncated fork, and
same-ID/title suppression. Do not change package versioning or changelog release
entries in the contribution branch.

## Ds4-py design

Pin Harness, Pax, and Pydantic AI to upstream PR head
`396e93f27c3c4e44513f2471cc90ba0fd5d57348`, using their respective workspace
subdirectories. This supersedes the original 0.79 backport and keeps all three
coherent at their 0.82.1 development versions without a uv source override.
Record the upstream PR and cleanup issue beside the temporary source pins.
Build the ds4-py wheel and inspect its metadata to prove that the agent extra
carries all three exact Git direct references before updating downstream
lockfiles.

Route `DS4Plugin.on_conversation_changed()` by reason:

- `title`: do nothing.
- `new` and `resume`: use existing `adopt_host_conversation()` behavior.
- `fork`: use a host-targeted native fork path with full/truncated metadata.

Add a native session operation that can adopt a caller-supplied fork ID. A full
fork keeps transcript, KV, checkpoints, decode policy, and session-scoped state
and relocates native save/step stores. It does not run reset-oriented identity
hooks.

A truncated fork uses the same identity/state-retention boundary but resets
native transcript/KV to the supplied retained prefix. Session-scoped extension
state survives. Validate that full-fork messages equal current native messages
and truncated-fork messages are a proper prefix before changing identity or
relocating stores. Failure must not leave records relocated under the wrong
identity.

Existing `new`, `switch`, and `resume` hooks and extension-free behavior remain
unchanged. `SessionStart` keeps its existing adoption behavior.

## Satyrn design

After ds4-py has a usable commit, update the existing `feat/pax-ui` branch to
it. Keep the two uncommitted production-boundary regressions and make them
pass:

- same-ID adoption retains DFlash, MTP, think budget, and acceptance metrics;
- foreground fork retains the same state under the new ID.

Add real Pax child/plugin coverage for first title and full fork where the
existing harness supports it. Close the review's configuration evidence gap by
leaving selected project TOML values unmasked by CLI arguments and adding a
minimal domain-default child invocation. Keep new/switch/resume reset coverage.

The review's minor Qwen-transition and adapter-validation suggestions remain
deferred unless required by the lifecycle implementation.

## Temporary dependency cleanup

Keep ds4-py#70 open after the temporary fork pin merges. Once upstream merges
and releases the contract:

1. Replace the three Git sources with coordinated released versions.
2. Remove any compatibility code that exists only for the fork.
3. Re-run ds4-py and Satyrn lifecycle suites.
4. Close ds4-py#70 after the released dependency is integrated.

## Validation

- New contract tests fail before the Pax implementation and pass after it.
- New native/adoption tests fail before the ds4-py implementation and pass
  after it.
- Satyrn's two retention tests already fail against the current pinned
  ds4-py/Pax path.
- Run each repository's focused tests and required static/regression gates.
- Open the upstream Pax PR from the fork branch and verify its CI status.
- Do not claim live native inference or PTY acceptance without running those
  checks separately.
