# Pax Conversation Lifecycle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preserve native and extension state correctly across Pax title, new/clear, resume, and fork events, using the upstream contract PR head while its release is pending.

**Architecture:** Add typed operation metadata to Pax's existing `ConversationChanged` event. Route that metadata through `AgentRuntime.adopt_host_conversation()` and a host-targeted native fork operation. Pin the same upstream PR commit for Harness, Pax, and Pydantic AI through ds4-py and Satyrn.

**Final adoption:** The original 0.79-backport steps below are historical. The final integration uses upstream PR head `396e93f27c3c4e44513f2471cc90ba0fd5d57348`, coherent 0.82.1 development packages, and no uv source override.

**Tech Stack:** Python 3.14, pytest, uv, devenv, pydantic-ai-pax, ds4-py native session/runtime, Satyrn model-free E2E harness.

**Spec:** `docs/specs/2026-12-18-pax-conversation-lifecycle-design.md`

## Global Constraints

- Do not monkeypatch Pax or infer lifecycle reasons from IDs/titles/messages.
- Keep the upstream PR based on `pydantic/pydantic-ai` `main` and free of version/changelog edits.
- Keep Harness, Pax, and Pydantic AI on the same upstream PR commit; do not mix the historical 0.79 backport with the final 0.82 integration.
- Pin immutable commit SHAs, never moving branches.
- Write and run focused failing tests before each runtime change.
- Do not run repository-wide Pydantic AI pytest, coverage, or Pyright locally; CI owns those gates.
- Run ds4-py and Satyrn's complete required static and portable gates.
- Creating the Pax fork, pushing its two branches, and opening the upstream PR are authorized.
- Stop for confirmation before pushing ds4-py or Satyrn branches, opening their PRs, or merging anything.
- Do not claim live native inference or PTY acceptance from model-free tests.

## Review Focus

- Same-ID clear/resume with unchanged ID/title: emit the explicit operation instead of suppressing it; Task 1 adds a same-identity publication test.
- Empty full fork versus `/new`: preserve fork metadata and native session state; Tasks 1 and 3 cover empty fork events and retention.
- Truncated fork with a non-prefix or equal-length message list: reject before identity or stores change; Task 2 adds invalid-prefix atomicity tests.
- Dynamic workspace versions: keep all three packages on one coherent commit; inspect built wheel metadata and downstream lock/import paths.
- First title during an in-flight first turn: do not reset mutated controls or metrics; Task 4 drives the real Satyrn Pax child through this path.

---

### Task 1: Pax conversation operation contract and temporary backport (historical)

**Files:**
- Modify in the upstream-PR worktree: `src/pydantic_ai_pax/pydantic_ai_pax/plugins/__init__.py`
- Modify in the upstream-PR worktree: `src/pydantic_ai_pax/pydantic_ai_pax/runtime/session.py`
- Modify in the upstream-PR worktree: `src/pydantic_ai_pax/docs/writing-plugins.md`
- Test: `tests/pax/test_sessions.py`
- Modify only in the backport worktree: `src/pydantic_ai_pax/pyproject.toml`

**Interfaces:**
- Produces: `ConversationChangeReason = Literal["title", "new", "resume", "fork"]`.
- Produces: `ConversationForkKind = Literal["full", "truncated"]`.
- Produces: `ConversationChanged.reason: ConversationChangeReason` and `ConversationChanged.fork_kind: ConversationForkKind | None`.
- Produces: upstream PR URL and a temporary-backport commit SHA for Task 3.

- [x] **Step 1: Create the fork and isolated upstream/backport worktrees**

Fork as `rochecompaan/pydantic-ai`, clone it under `/home/roche/projects/satyrn/pydantic-ai`, and add the upstream remote. Create `feat/pax-conversation-lifecycle` from `upstream/main` in a sibling worktree. Create `pax-0.79-conversation-lifecycle` from upstream tag `v2.79.0` in a second sibling worktree. Run `make install` in the PR worktree and read `AGENTS.md`, `agent_docs/index.md`, `tests/AGENTS.md`, and `src/pydantic_ai_pax/AGENTS.md` in full.

- [x] **Step 2: Add failing operation-event tests**

In `tests/pax/test_sessions.py`, add `test_conversation_change_events_describe_operations`. Drive a real saved `Session` through first-save/title, empty full fork, non-empty truncated fork, clear, resume, and rename. Assert exact `(reason, fork_kind)` values, including `("fork", "full")` for an empty full fork and `("new", None)` for empty clear. Add `test_explicit_resume_with_unchanged_identity_still_publishes_resume` to prove that an explicit same-ID resume emits `reason="resume"` even when the ID/title tuple is unchanged. Extend the existing full/truncated fork assertions with the new fields.

- [x] **Step 3: Run the new tests and confirm RED**

Run: `uv run pytest tests/pax/test_sessions.py -q`

Expected: failures because `ConversationChanged` has no `reason`/`fork_kind`, and same-identity resume is suppressed.

- [x] **Step 4: Implement typed metadata and explicit publication**

Add the two exported Literal aliases and event fields in `plugins/__init__.py`. Change `Session._publish()` to require keyword-only `reason` and optional `fork_kind`, populate all five call sites, and pass `fork_kind="full"` only when `message_count` retains the complete history. Suppress repeated title publication by ID/title, but always publish explicit new/resume/fork operations, including unchanged-identity operations. Update existing event-equality expectations and the plugin documentation.

- [x] **Step 5: Run focused upstream checks**

Run:
```bash
uv run pytest tests/pax/test_sessions.py tests/pax/test_session_naming.py -q
PYRIGHT_PYTHON_IGNORE_WARNINGS=1 uv run pyright \
  src/pydantic_ai_pax/pydantic_ai_pax/plugins/__init__.py \
  src/pydantic_ai_pax/pydantic_ai_pax/runtime/session.py
```

Expected: tests and focused Pyright pass. Let pre-commit run its configured lint/format/complexity hooks on commit; fix only relevant failures.

- [x] **Step 6: Commit the clean upstream change**

Commit only the event, session, tests, and plugin documentation with `fix(pax): describe conversation change operations`.

- [x] **Step 7: Push the PR branch and open the upstream PR**

Read and follow `.agents/skills/pushing-commits-to-the-repo/SKILL.md`, including its branch-context requirements. Push `feat/pax-conversation-lifecycle` to the fork. Open the PR against `pydantic/pydantic-ai:main` with title ``Add operation metadata to `ConversationChanged` ``, `Closes #18627`, a concise downstream explanation, and the exact focused checks. Check CI and address code/test failures; report separately if maintainer approval is required to start CI.

- [x] **Step 8: Backport the fix and pin compatible package metadata**

Cherry-pick the clean upstream commit onto `pax-0.79-conversation-lifecycle` and run `make install` in that worktree. In a separate backport-only commit, adjust only the dynamic-version settings in `src/pydantic_ai_pax/pyproject.toml` so distance from `v2.79.0` does not bump or suffix the Pax, Harness, or core versions. Build the Pax wheel and inspect `METADATA`: it must be `Version: 0.79.0`, require `pydantic-ai-harness==0.79.0` with its existing extras, and require `pydantic-ai-slim==2.79.0` with its existing extras. Re-run the two focused Pax test files. Do not cherry-pick this packaging commit into the PR branch.

- [x] **Step 9: Push the backport and record its immutable SHA**

Push `pax-0.79-conversation-lifecycle` to the fork. Record `git rev-parse HEAD` as `<pax-backport-sha>` for Task 3 and verify that `git ls-remote origin` returns the same SHA.

### Task 2: Ds4-py reason-aware native adoption primitive

**Files:**
- Modify: `src/ds4py/engine/session.py`
- Modify: `src/ds4py/runtime.py`
- Test: `tests/engine/test_session.py`
- Test: `tests/agent/test_runtime.py`

**Interfaces:**
- Consumes: no Pax types; the core runtime owns its own Literal aliases.
- Produces: `HostConversationReason = Literal["title", "new", "resume", "fork"]` and `HostForkKind = Literal["full", "truncated"]`.
- Produces: `Session.fork(new_id: str | None = None, *, restore: Callable[[], Mapping[str, object] | None] | None = None) -> str`.
- Produces: `AgentRuntime.adopt_host_conversation(conversation_id: str, messages: Sequence[ModelMessage], *, reason: HostConversationReason = "resume", fork_kind: HostForkKind | None = None) -> None`.

- [x] **Step 1: Establish the ds4-py baseline**

In `/home/roche/projects/satyrn/ds4-py/.worktrees/pax-conversation-lifecycle`, run `devenv shell`, then `uv sync --frozen --extra agent` and `uv run --frozen --extra agent pytest tests/engine/test_session.py tests/agent/test_runtime.py -q`. Record the clean baseline before edits.

- [x] **Step 2: Write failing native lifecycle tests**

Add engine coverage proving that a targeted fork retains transcript, decode step, and a value from `Session.state()`, and that an optional restore callback can replace native history without closing that state. Add runtime tests proving that `reason="title"` is a no-op, full fork retains native/session state and skips identity hooks, and truncated fork keeps only the supplied prefix while retaining session state. Add invalid full/equal-truncated/non-prefix cases asserting that identity, messages, record path, and state remain unchanged.

- [x] **Step 3: Run the focused tests and confirm RED**

Run: `uv run --frozen --extra agent pytest tests/engine/test_session.py tests/agent/test_runtime.py -q`

Expected: failures for the new signature and unimplemented retention behavior.

- [x] **Step 4: Implement targeted full/truncated native forks**

Extend `Session.fork()` without changing its no-argument behavior. Keep its existing event semantics and close no session-scoped state. In `AgentRuntime`, validate reason/fork-kind combinations before mutation. Title requires the current ID and performs no adoption activity. Full fork requires exact message equality. Truncated fork requires a proper prefix. Reuse the existing adoption activity slot and store relocation conventions, but never run reset-oriented identity hooks for title or fork. Reset native transcript/binder/context only for truncated fork.

- [x] **Step 5: Run the focused tests and confirm GREEN**

Run: `uv run --frozen --extra agent pytest tests/engine/test_session.py tests/agent/test_runtime.py -q`

Expected: all focused tests pass, including existing identity-hook coverage.

- [x] **Step 6: Commit the native primitive**

Commit the four files with `fix(agent): preserve state across hosted forks`.

### Task 3: Route Pax events in ds4-py and use the backport

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Modify: `src/ds4py/pax_plugin.py`
- Test: `tests/agent/test_pax_plugin.py`

**Interfaces:**
- Consumes: `<pax-backport-sha>` and the Task 1 event fields.
- Consumes: Task 2's `reason` and `fork_kind` arguments.
- Produces: a ds4-py commit SHA that Satyrn can pin after the branch is pushed.

- [x] **Step 1: Pin the exact backport and verify resolution**

Replace `pydantic-ai-pax==0.79.0` with a Git direct reference to `rochecompaan/pydantic-ai@<pax-backport-sha>` and `#subdirectory=src/pydantic_ai_pax`. Add a short comment naming the upstream PR and ds4-py#70. Run `uv lock`, then verify the lock selects the Git Pax source while Harness remains 0.79.0. Import `ConversationChanged` and assert its new fields at runtime.

- [x] **Step 2: Add a failing real-plugin retention test**

In `test_pax_plugin.py`, drive the real `Session` and `DS4Plugin` through startup, first-save/title, empty full fork, non-empty full fork, truncated fork, clear, and resume. Seed a native `Session.state()` marker and decode policy before title/fork. Assert retention and identity-hook behavior for title/forks, retained-prefix messages for truncated fork, and reset/restore behavior for clear/resume. Assert empty full fork remains distinguishable from clear.

- [x] **Step 3: Run the real-plugin test and confirm RED**

Run: `uv run --frozen --extra agent pytest tests/agent/test_pax_plugin.py -q`

Expected: the new retention assertions fail because the plugin still sends every event through reset-oriented adoption.

- [x] **Step 4: Route the typed event reasons**

In `DS4Plugin.on_conversation_changed()`, pass `event.reason` and `event.fork_kind` to `adopt_host_conversation()`. Keep `SessionStart` on its existing explicit resume/default adoption path. Use exhaustive typed handling for malformed reason/fork-kind combinations; do not add ID/message inference.

- [x] **Step 5: Run focused plugin/runtime checks**

Run: `uv run --frozen --extra agent pytest tests/agent/test_pax_plugin.py tests/agent/test_pax_hosted.py tests/agent/test_runtime.py -q`

Expected: all pass, including existing hosted new/resume/fork history behavior.

- [x] **Step 6: Run ds4-py's required gates and build**

Run:
```bash
uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
HOME=/tmp/ds4-quality-empty-home uv run --frozen --extra agent pytest -m "not build and not live" -q
uv build --wheel
unzip -l dist/*.whl | grep -q 'ds4py/abi/Makefile.lib'
```

Expected: static gate, portable suite, and package check pass. Do not interpret this as live native or PTY evidence.

- [x] **Step 7: Commit the ds4-py integration**

Commit the source pin, lockfile, plugin routing, and tests with `fix(pax): honor conversation lifecycle reasons`.

### Task 4: Publish ds4-py after review, then finish Satyrn #60

**Files:**
- Modify in Satyrn `.worktrees/pax-ui`: `pyproject.toml`
- Modify in Satyrn `.worktrees/pax-ui`: `uv.lock`
- Modify in Satyrn `.worktrees/pax-ui`: `tests/e2e/model_free/test_harness_pax.py`
- Modify in Satyrn `.worktrees/pax-ui`: `docs/specs/2026-12-18-pax-ui-design.md`

**Interfaces:**
- Consumes: the reviewed and pushed Task 3 ds4-py commit SHA.
- Consumes: Task 2's explicit title/full-fork arguments.
- Produces: a verified Satyrn `feat/pax-ui` head ready for whole-branch review.

- [x] **Step 1: Add Satyrn's real-child regression before changing its dependency**

Extend `_PAX_SITE_CUSTOMIZE` so an opt-in lifecycle scenario runs the real contributed `/dflash`, `/mtp`, and `/think-budget` commands before `TurnStart`, seeds acceptance metrics, and records controller state. After the real turn ends, call the host conversation's actual `fork()` and record final state. Assert first title and full fork retain all controls and metrics. Leave `draft_tokens=7`, `builtin_mtp_draft_tokens=4`, `mtp_p_min=0.2`, `top_k=40`, `top_p=0.9`, and `min_p=0.2` as TOML-only values in the mixed project/CLI case. Add a minimal child case asserting DFlash `auto`, `draft_tokens=5`, think budget `5000/2.0`, MTP `auto`, `builtin_mtp_draft_tokens=3`, `mtp_p_min=1.0`, and unmerged sampling fields as `None`. Run the lifecycle scenario against the current dependency and confirm it fails; the configuration cases characterize existing resolution and may pass.

- [ ] **Step 2: Review and publish ds4-py at the delivery checkpoint**

Present the verified ds4-py branch and request confirmation before any outward action. Once confirmed, push `feat/pax-conversation-lifecycle` and open the ds4-py PR. Run the required `pr-review-loop` on that open PR, handle findings, rerun affected gates, and record the loop evidence and final head SHA in the PR description before requesting human review. Keep ds4-py#70 open for the eventual released-Pax cleanup.

- [ ] **Step 3: Pin Satyrn to the pushed ds4-py SHA**

Update Satyrn's ds4-py Git source to the exact Task 3/Step 2 SHA and regenerate `uv.lock`. Verify that Harness, Pax, and Pydantic AI resolve from the final upstream PR head without a uv source override. Update the two existing direct adoption regressions to pass `reason="title"` and `reason="fork", fork_kind="full"` explicitly.

- [ ] **Step 4: Run focused Satyrn lifecycle and composition tests**

Run: `uv run --frozen pytest tests/e2e/model_free/test_harness_pax.py -q`

Expected: both existing retention regressions, the real-child title/fork regression, configuration precedence/default cases, and all prior Pax tests pass. The startup identity hook remains present; first title and full fork add no reset pair.

- [ ] **Step 5: Update lifecycle design evidence and run Satyrn's gates**

Update the Pax UI design's lifecycle section to describe reason-aware title/new/resume/fork behavior and link the upstream PR and ds4-py#70 cleanup tracker. Run:
```bash
uv run --frozen prek run --all-files --show-diff-on-failure
bash tests/ds4_tools_test.sh
uv run --frozen pytest tests/e2e/model_free --cov=satyrn_agent --cov-branch --cov-report=term-missing --cov-fail-under=100
```

Expected: all gates and the 100% coverage gate pass. Live native and PTY acceptance remain unrun unless separately executed.

- [ ] **Step 6: Commit the Satyrn integration**

Commit only the dependency, lifecycle/configuration tests, and design evidence with `fix(pax): retain controls across host lifecycle events`.

### Task 5: Final verification and handoff

**Files:**
- Review only unless a finding requires a scoped fix: all task diffs and the three issue/PR threads.

**Interfaces:**
- Consumes: all committed branch heads and recorded command evidence.
- Produces: an explicit merge/no-merge assessment and residual live/PTY risks.

- [ ] **Step 1: Verify clean committed state and dependency provenance**

Record each branch head and clean status. Verify that the upstream PR branch contains no packaging override, ds4-py pins its exact head for all three workspace packages, and Satyrn pins the reviewed ds4-py SHA without a uv source override.

- [ ] **Step 2: Run a fresh whole-change reviewer**

Give a fresh reviewer the approved design, plan, issue #18627/#70/#60, all three diffs, and the exact gate evidence. Require severity-ranked findings and explicit assessment of title, empty/full/truncated fork, same-ID new/resume, store relocation, and temporary dependency cleanup.

- [ ] **Step 3: Resolve blocking findings and report the handoff**

Fix any Critical/Important findings with focused regressions and rerun affected gates. Report the upstream PR and CI state, ds4-py PR state, Satyrn local head, test totals, and unrun live/PTY checks. Do not merge or make additional pushes without confirmation.
