# Pax Production Acceptance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Close issue #54's packaged Pax conformance, command/status, reload, and native acceptance gaps while keeping the stock frontend as the default.

**Architecture:** Reuse `AgentRuntime` and Pax's public conversation, command, status, interruption, and plugin-loader APIs. Add thin Pax adapters in focused modules, prove them through real packaged-session and PTY boundaries, and collect native replay evidence with the existing restore tooling.

**Tech Stack:** Python 3.14, devenv, uv, pytest, Pax/Harness 0.79.0, Pydantic AI 2.79.0, PTY subprocesses, ds4 native CUDA, Qwen 3.8, Bonsai.

**Spec:** `docs/specs/2026-12-11-pax-production-acceptance-design.md`, `docs/specs/2026-12-05-pax-integration-design.md`, and GitHub issue #54.

## Global Constraints

- Stack on `feat/pax-experimental-frontend` at `859afe5`; do not rewrite #51 or #56.
- Keep the stock TUI as default and keep Pax opt-in with the existing dependency pins.
- Do not ship `DS4_FAKE_ENGINE`, `runtime_override`, or another test-only production seam.
- Reuse existing low-level hosted tests; add proof only for uncovered caller-visible contracts.
- Use `Conversation.commit_messages()` for between-turn host history replacement.
- Keep exactly one terminal persistence record and never claim KV reuse after missing/stale fallback.
- Do not change the default frontend; #55 owns that decision.
- Confirm with `satyrn-agent` immediately before native builds or model runs. Use a fresh native library and record its source identity.
- Run commands from this worktree through `devenv shell -- uv run --frozen --extra agent ...`.

## Review Focus

- Compaction rewrites native state but the Pax commit fails: re-adopt the Pax head and force fresh render; Task 3 tests this.
- `/interrupt` is typed between turns: it must not cancel its own command; Task 3 makes it available only during a turn and tests that boundary.
- A plugin reload leaves old native capabilities bound: the PTY reload must run a new prompt and produce one coherent terminal record; Task 2 covers it.
- A terminal assertion times out: the PTY test must save raw output, terminate, and reap the child; Task 2 checks cleanup with a failing expectation.
- Missing or stale native payloads look like valid host history: native evidence must show rebuild prefill rather than reuse; Task 4 inspects events and restore provenance.
- A response includes private compaction summary tokens: Pax `/usage` must show exact native usage without displaying summary text; Tasks 1 and 4 cover portable and native usage respectively.

---

### Task 1: Packaged Session Lifecycle Conformance

**Files:**
- Modify: `tests/agent/test_pax_plugin.py`
- Modify only when a test exposes a real defect: `src/ds4py/pax_plugin.py`

**Interfaces:**
- Consumes: `DS4Plugin`, `DS4Settings`, real `Session`, `SessionStart`, `TurnStart`, `TurnEnd`, `SessionEnd`, and the existing fake-native helpers.
- Produces: maintained packaged-plugin coverage for lifecycle behavior not already owned by `test_pax_hosted.py`.

- [x] **Step 1: Add the failing lifecycle scenarios**

Add `test_packaged_plugin_covers_stream_tools_and_conversation_lifecycle` and `test_packaged_plugin_cancellation_reconciles_one_terminal_record`. Drive real Pax sessions through the existing `_load_plugin` boundary. Assert text and thinking deltas, a real Pax `write_file`/`read_file` round, `/new` and `/clear`, valid resume, truncated rewind, foreground fork, exact ds4/Pax messages, native token reset where required, and one complete or interrupted terminal record. Keep missing/stale KV and rejected-image coverage in their existing owner tests; reference them from the lifecycle matrix rather than copying them.

- [x] **Step 2: Run the new scenarios and classify RED**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_plugin.py
```

Expected: any failure identifies a packaged-plugin lifecycle defect. If the scenario itself is wrong, fix the fixture before changing production. Record unavailable baseline proof if a scenario already passes.

- [x] **Step 3: Implement only the smallest exposed plugin fix**

Do not add lifecycle behavior already supplied by Pax or the hosted runtime. Rerun the focused file until green.

- [x] **Step 4: Run sibling hosted and stock lifecycle tests**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_plugin.py tests/agent/test_pax_hosted.py \
  tests/agent/test_runtime.py tests/agent/test_tui_interruption.py
```

Expected: PASS.

- [x] **Step 5: Commit packaged conformance**

```bash
git add tests/agent/test_pax_plugin.py src/ds4py/pax_plugin.py
git commit -m "test(pax): cover packaged session lifecycle"
```

### Task 2: Real PTY Conformance and Plugin Reload

**Files:**
- Create: `tests/pax_pty_support.py`
- Create: `tests/agent/test_pax_pty.py`

**Interfaces:**
- Consumes: the installed `ds4py --ui pax` launcher and real Pax child process.
- Produces: a test-child `sitecustomize` fake; a PTY driver with `expect()`, `send()`, and guaranteed cleanup; terminal and reload regressions.

- [x] **Step 1: Write the failing real-terminal test**

Create deterministic prompt responses for text/thinking, `write_file`/`read_file`, `/new`, `/clear`, `/resume`, slow cancellation, and a prompt after `/plugins reload ds4`. Inject the fake only in the child by generating a temporary `sitecustomize.py` containing the test-only fake from `tests/agent/test_pax_pty.py`. Use the actual launcher and isolated `DS4_PAX_HOME`. Assert terminal markers, created file contents, interrupted/ready reconciliation, reload success, a post-reload response, and fresh-process resume. Inspect host and ds4 terminal records for one coherent outcome.

- [x] **Step 2: Add a cleanup negative control and run RED**

Make one expectation fail deliberately in a focused development run. Assert that the driver writes the raw transcript, terminates, and reaps the child. Remove the deliberate failure, then run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_pty.py
```

Expected: FAIL before the support exists; no live `pax` or Python child remains after either outcome.

- [x] **Step 3: Implement test-only fake injection and the PTY driver**

Port only the spike's deterministic model behavior and PTY mechanics. Do not change production composition. Strip terminal control sequences while retaining raw output, bound every wait, avoid fixed sleeps as readiness checks, and always close the master fd.

- [x] **Step 4: Run terminal and launcher tests GREEN**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_pty.py tests/agent/test_pax_launcher.py \
  tests/agent/test_pax_plugin.py
```

Expected: PASS with real plugin reload and one recorder after the next prompt.

- [x] **Step 5: Commit terminal conformance**

```bash
git add tests/pax_pty_support.py tests/agent/test_pax_pty.py
git commit -m "test(pax): add real terminal conformance"
```

### Task 3: Native Commands, Status, and Compaction Synchronization

**Files:**
- Create: `src/ds4py/pax_status.py`
- Create: `src/ds4py/pax_commands.py`
- Modify: `src/ds4py/pax_plugin.py`
- Create: `tests/agent/test_pax_plugin.py`
- Modify: `tests/agent/test_pax_pty.py`

**Interfaces:**
- Consumes: `AgentRuntime`, `Conversation`, `PluginHost.interrupt()`, `SessionEvent`, and Pax `Command`/`StatusSegment`.
- Produces: `DS4Status(runtime)` with `segment()`, `context_report()`, `engine_report()`, `handle_event()`, and `close()`; `native_commands(runtime, conversation, status, interrupt, turn_active) -> list[Command]`.

- [x] **Step 1: Write failing command and status tests**

Cover native context counts and sync plan, engine identity/status/error, no-op and successful `/compact`, exact Pax/runtime/save history after compaction, commit-failure fresh-render recovery, active-turn-only `/interrupt`, and built-in `/usage` visibility of native response usage. Assert no custom `/usage` registration conflict. Add a PTY assertion for `/context`, `/usage`, `/engine`, and a compacted continuation only where it proves terminal wiring beyond the focused tests.

- [x] **Step 2: Run command tests RED**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_plugin.py
```

Expected: FAIL because the adapters and plugin command/status contributions do not exist.

- [x] **Step 3: Implement `DS4Status` and native commands**

Subscribe to existing runtime events, keep synchronous status work cheap, and unsubscribe at session end. Implement `/context`, `/compact`, `/interrupt`, and `/engine`; leave `/usage` to Pax. After compaction, commit exact runtime messages and save native state. On host-commit failure, re-adopt the unchanged host head before reporting the error.

- [x] **Step 4: Run focused and sibling tests GREEN**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_plugin.py \
  tests/agent/test_pax_pty.py tests/agent/test_context_commands.py \
  tests/agent/test_compaction_integration.py tests/agent/test_tui_commands.py
```

Expected: PASS, with unchanged stock frontend behavior.

- [x] **Step 5: Commit commands and status**

```bash
git add src/ds4py/pax_status.py src/ds4py/pax_commands.py src/ds4py/pax_plugin.py \
  tests/agent/test_pax_plugin.py tests/agent/test_pax_pty.py
git commit -m "feat(pax): expose native commands and status"
```

### Task 4: Native Acceptance Runbook and Evidence

**Files:**
- Modify: `docs/development.md`
- Create: `docs/reports/2026-12-12-pax-production-acceptance.md`
- Modify: `docs/specs/2026-12-05-pax-integration-design.md`
- Reuse: `bench/restore_check.py`, `bench/restore_plan.py`, and existing native inspection tools.
- Create: `bench/pax_native_acceptance.py` for the compaction, cancellation, and reserve scenarios.

**Interfaces:**
- Consumes: a fresh native build, Qwen 3.8 at 32768 context, Bonsai at 16384 context, and Pax-generated save/event artifacts.
- Produces: reproducible commands and concise native evidence, including exact replay and KV provenance.

- [x] **Step 1: Document the native protocol before running it**

Write exact setup and acceptance commands for streaming/thinking, tools, cancellation, manual and context-reserve compaction, valid fresh-process resume, missing/stale KV fallback, `/plugins reload ds4`, one terminal recorder, `/context`, `/usage`, and `/engine`. Include restore/replay commands that operate on a Pax-generated save and distinguish KV extension from rebuild prefill. Documentation needs no new automated test under the Testing Value Gate.

- [x] **Step 2: Confirm GPU availability and build fresh native artifacts**

Immediately before native work, confirm with `satyrn-agent`. Resolve the intended ds4 source tree, build from that clean source with `CUDA_ARCH=sm_86`, run `ds4py check`, and record source commit, model/library hashes, ds4-py head, GPU, driver, backend, and context. Do not use an old experimental library without explicitly recording and approving why.

- [ ] **Step 3: Run Qwen 3.8 primary acceptance**

Use `Qwen3.8-27B-Q4_K_M.gguf`, `ctx=32768`, fixed sampling, and the documented commands. Save terminal logs, events, saves, and restore/replay artifacts outside git. A passing claim requires reserve-compaction evidence, fresh-process exact sampled-token replay, valid KV extension, missing/stale rebuild prefill, successful post-reload generation, and one terminal persistence record.

The maintained `reserve` scenario passes at `bafb0c6`: one `ReserveReached`, one `compaction_finished(reason="reserve", outcome="compacted")`, status success, and the output marker present. The earlier failure at `83c2c7d` looped through 28 `ReserveReached` events and 27 reserve compactions; `b337b67` fixed the loop and the scenario now carries droppable history so recovery can free room.

- [x] **Step 4: Run the Bonsai regression**

Use `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, `ctx=16384`, and the same applicable protocol. Record any unsupported model-specific case explicitly rather than silently skipping it.

- [x] **Step 5: Write the report and update the lifecycle matrix**

Record commands, identities, hardware, results, artifact locations, failures, and any follow-up issue. Do not commit bulky traces. Update the design matrix to distinguish maintained portable evidence from completed native evidence. If a native gate fails, fix it with a regression test where portable proof is meaningful, rerun the affected gate, and do not mark #54 accepted yet.

- [x] **Step 6: Commit the runbook and evidence**

```bash
git add docs/development.md docs/reports/2026-12-12-pax-production-acceptance.md \
  docs/specs/2026-12-05-pax-integration-design.md bench/pax_native_acceptance.py
git commit -m "docs(pax): record production acceptance"
```

### Task 5: Full Verification and Stacked Delivery

**Files:**
- Modify: `README.md`
- Modify: `docs/specs/2026-12-11-pax-production-acceptance-design.md`
- Modify: `docs/plans/2026-12-11-pax-production-acceptance.md`

- [x] **Step 1: Document user-facing Pax behavior**

Document the four ds4 commands, built-in `/usage`, native status, compaction synchronization, plugin reload, and remaining experimental limits. Mark completed plan steps and record any native limitation plainly.

- [x] **Step 2: Run the complete static and portable gates**

```bash
devenv shell -- uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
devenv shell -- uv run --frozen --extra agent pytest -m "not build and not live" -q
```

Expected: PASS. Keep mechanical formatting in a separate commit from behavior changes.

- [x] **Step 3: Verify packaging and workflow syntax**

```bash
devenv shell -- uv build --wheel
unzip -l dist/*.whl | grep -q 'ds4py/abi/Makefile.lib'
unzip -l dist/*.whl | grep -q 'ds4py/pax_commands.py'
unzip -l dist/*.whl | grep -q 'ds4py/pax_status.py'
actionlint .github/workflows/ci.yml
```

Expected: all commands succeed.

- [x] **Step 4: Commit final documentation**

```bash
git add README.md docs/specs/2026-12-11-pax-production-acceptance-design.md \
  docs/plans/2026-12-11-pax-production-acceptance.md
git commit -m "docs(pax): document production frontend controls"
```

- [ ] **Step 5: Review, push, and open the stacked PR**

Run `pr-review-loop`, address findings with regression evidence, and rerun it after every pushed code change. Push `feat/pax-production-acceptance` and open a PR with base `feat/pax-experimental-frontend`, `Refs #54`, portable commands/results, native Qwen/Bonsai evidence, and the explicit statement that the stock frontend remains the default.
