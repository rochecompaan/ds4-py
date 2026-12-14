# Pax Experimental Frontend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Package the validated Pax plugin behind `ds4py --ui pax` while preserving the stock frontend as the default and the spike's single-session safety limits.

**Architecture:** A small launcher writes an isolated, trusted Pax plugin declaration that imports the installed `ds4py.pax_plugin:DS4Plugin` directly, then starts Pax with `--minimal`. The plugin owns one native `AgentRuntime` per Pax session and brackets stock Pax turns with the hosted-runtime APIs from #51. No spike directory, plugin copy, `PYTHONPATH`, fake-engine switch, or runtime-override seam ships in production.

**Tech Stack:** Python 3.14, devenv, uv, pytest, Pydantic AI 2.79.0, Harness/Pax 0.79.0.

**Spec:** `docs/specs/2026-12-05-pax-integration-design.md` and GitHub issue #53.

## Global Constraints

- Stack this branch on `feat/pax-runtime-foundation` at PR #51; do not rewrite or merge #51.
- Keep the stock TUI as the default and preserve existing CLI behavior when `--ui` is omitted.
- Pin the existing Pax/Harness 0.79.0 dependencies; keep devenv + uv canonical.
- Use native ds4 compaction; disable Pax naming, code mode, speculative code mode, background execution, and multiple web sessions.
- Use one plain `StepPersistence` recorder over the host store and the hosted lifecycle APIs from #51.
- Do not ship the spike's `DS4_FAKE_ENGINE` branch or `runtime_override` test seam.
- Start with fresh Pax conversation history; existing ds4 session migration is out of scope.
- Do not change the default frontend or implement #54's native acceptance/commands work here.
- This plan is CPU-only. Do not load a model into the GPU or run native CUDA tests without coordinating with the satyrn-agent peer first.

## Review Focus

- A user supplies stock-only options with `--ui pax`: reject them clearly instead of silently ignoring them; Task 1 covers this.
- Pax is not installed or exits unsuccessfully: return a useful error or the child exit status; Task 1 covers both.
- Automatic naming or code mode becomes enabled by a saved Pax preference: the launcher must overwrite it on every launch; Task 1 pre-seeds unsafe values and checks the launched configuration.
- Pax and ds4 persistence recorders could both publish terminal events: Task 2 drives a real Pax `Session` and checks one recorder and one complete snapshot.
- A rejected image could leave an unsupported host message that breaks later resume: Task 2 checks host-head removal and subsequent text generation.

---

### Task 1: Opt-in CLI and Isolated Pax Launcher

**Files:**
- Modify: `src/ds4py/agent_cli.py`
- Create: `src/ds4py/pax_launcher.py`
- Create: `src/ds4py/pax_plugin.py` with `DS4Settings` only
- Create: `tests/agent/test_pax_launcher.py`

**Interfaces:**
- Consumes: existing `agent_cli.parser()` and `agent_cli.main()` contracts.
- Produces: `DS4Settings`, a Pydantic model containing native engine/runtime settings; `run_pax(args: argparse.Namespace) -> int`; and Pax declaration factory `ds4py.pax_plugin:DS4Plugin` for Task 2.

- [ ] **Step 1: Write launcher behavior tests** (superseded: the launcher now starts `python -m ds4py.pax_entrypoint` with a fake child interpreter, not a temporary `pax` executable)

Use a real temporary executable named `pax` to record argv/environment, and call the public `ds4py.cli.main()` boundary. Cover an interactive launch, a noninteractive prompt, engine-setting propagation, isolated XDG paths, safe saved settings, the packaged plugin factory, rejection of `--trace`/`--prefix-file`/rolling context, missing `pax`, and child exit-status propagation. Pre-seed unsafe naming/code-mode settings so the test proves they are overwritten. Existing `test_agent_cli_interactive_constructs_and_runs_tui` proves the omitted-`--ui` default.

- [ ] **Step 2: Run the launcher tests and verify RED**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_launcher.py
```

Expected: FAIL because `--ui` is not recognized; no production launcher exists.

- [ ] **Step 3: Implement the CLI selector, settings, and launcher**

Add `--ui {stock,pax}` with default `stock`. Dispatch Pax before opening the stock runtime. Map supported engine, sampling, tool-profile, request-limit, read-only, trust, system, and prompt options into `DS4Settings`; reject stock-only options. Save `PluginSettings(id="ds4", factory="ds4py.pax_plugin:DS4Plugin", ...)`, force safe settings, and run `python -m ds4py.pax_entrypoint` with the child interpreter, without a shell, using `--minimal -x ds4 -m ds4:current`. Do not add `PYTHONPATH` or copy a plugin.

- [ ] **Step 4: Run focused CLI tests and verify GREEN**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_launcher.py tests/agent/test_noninteractive.py \
  tests/agent/test_agent_composition.py
```

Expected: PASS, including the unchanged stock frontend tests.

- [ ] **Step 5: Commit the launcher**

```bash
git add src/ds4py/agent_cli.py src/ds4py/pax_launcher.py src/ds4py/pax_plugin.py tests/agent/test_pax_launcher.py
git commit -m "feat(cli): add opt-in Pax launcher"
```

### Task 2: Packaged Pax Plugin Lifecycle

**Files:**
- Modify: `src/ds4py/pax_plugin.py`
- Create: `tests/agent/test_pax_plugin.py`

**Interfaces:**
- Consumes: Task 1's `DS4Settings` and declaration; #51's `AgentRuntime.hosted_capabilities(store)`, `adopt_host_conversation(...)`, `begin_hosted_turn()`, and `end_hosted_turn(outcome=..., error=...)`.
- Produces: `DS4Plugin(Plugin[DS4Settings])`, the installed `ds4:` provider and session/turn adapter used by Pax.

- [ ] **Step 1: Write the real-Pax plugin turn test**

Build a real fake-native `AgentRuntime`, substitute only the native engine-open boundary, and load `DS4Plugin` through Pax's `load_plugin`. Drive `SessionStart`, `TurnStart`, a real stock `Session.prompt`, and `TurnEnd`. Assert the scripted answer, matching ds4/Pax history, successful runtime state, exactly one `StepPersistence`, one complete terminal event, and a complete snapshot.

- [ ] **Step 2: Run the plugin test and verify RED**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_plugin.py
```

Expected: FAIL because `DS4Plugin` and its runtime composition do not exist.

- [ ] **Step 3: Implement the packaged plugin and verify the turn GREEN**

Port the spike's provider/capability filtering and lifecycle hooks, updated for #51's explicit `end_hosted_turn` outcomes. Compose native resources in one production function and close them with the session. Exclude the spike-only fake runtime and override paths.

Run the Task 2 test command. Expected: PASS.

- [ ] **Step 4: Add rejected-image host-head coverage RED→GREEN**

Add a test that completes a text turn, submits an unsupported image, and verifies that only that submission is removed from the Pax head before a later text turn succeeds. Run it before implementation and confirm failure if the plugin lacks the rejection repair; then implement the narrow repair and rerun the complete plugin file.

- [ ] **Step 5: Run sibling hosted tests and commit**

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_plugin.py tests/agent/test_pax_hosted.py \
  tests/agent/test_pax_launcher.py
git add src/ds4py/pax_plugin.py tests/agent/test_pax_plugin.py
git commit -m "feat(pax): package the ds4 plugin"
```

Expected: PASS with no changes to the hosted-runtime implementation.

### Task 3: Documentation, Design Status, and Package Verification

**Files:**
- Modify: `README.md`
- Modify: `docs/specs/2026-12-05-pax-integration-design.md`
- Add: `docs/plans/2026-12-09-pax-experimental-frontend.md`

- [ ] **Step 1: Document the experimental frontend**

Document `ds4py --ui pax`, noninteractive prompts, `DS4_PAX_HOME`, supported native options, fresh-history scope, disabled features, and the stock fallback. Update the design status from production-launcher pending to implemented; leave native acceptance and terminal conformance in #54. Documentation needs no new automated test under the Testing Value Gate.

- [ ] **Step 2: Run the complete static and portable gates**

```bash
devenv shell -- uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
devenv shell -- uv run --frozen --extra agent pytest -m "not build and not live" -q
```

Expected: PASS with no native/live tests claimed.

- [ ] **Step 3: Verify the wheel**

```bash
devenv shell -- uv build --wheel
unzip -l dist/*.whl | grep -q 'ds4py/abi/Makefile.lib'
unzip -l dist/*.whl | grep -q 'ds4py/pax_plugin.py'
unzip -l dist/*.whl | grep -q 'ds4py/pax_launcher.py'
actionlint .github/workflows/ci.yml
```

Expected: all commands succeed. The wheel contains both new production modules and the existing ABI Makefile.

- [ ] **Step 4: Commit documentation and verification artifacts**

```bash
git add README.md docs/specs/2026-12-05-pax-integration-design.md docs/plans/2026-12-09-pax-experimental-frontend.md
git commit -m "docs(pax): document experimental frontend"
```

After the tasks, run the required `pr-review-loop`, address findings with regression evidence, push `feat/pax-experimental-frontend`, and open a PR whose base is `feat/pax-runtime-foundation`, not `main`.
