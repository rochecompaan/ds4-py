# Pax Agent Extensions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let downstream `AgentExtension` implementations compose their configured runtime, identity hooks, commands, and status in the experimental Pax frontend.

**Architecture:** The launcher passes an importable extension class and the original CLI arguments to the Pax child through environment values. The child reconstructs the extension and reuses `compose_runtime()` and the existing hosted identity lifecycle. An optional structural protocol returns downstream Pax commands and status segments without changing the stock extension protocol.

**Tech Stack:** Python 3.14, devenv, uv, pytest, Pydantic AI 2.79.0, Harness/Pax 0.79.0.

**Spec:** `docs/specs/2026-12-16-pax-agent-extension-design.md` and GitHub issue #58.

## Global Constraints

- Keep the stock frontend as the default and preserve all current Pax option restrictions.
- Keep the fixed `ds4py.pax_plugin:DS4Plugin` declaration and isolated Pax home.
- Keep `AgentExtension`, `DefaultAgentExtension`, and `DS4Settings` unchanged.
- Use `DS4_PAX_EXTENSION_FACTORY` and `DS4_PAX_EXTENSION_ARGV` only for the child handoff. Do not persist the original invocation.
- Require a top-level importable extension class with a no-argument constructor for Pax.
- Resolve extension configuration exactly once in the Pax child. Stock dispatch continues to resolve it in the parent.
- Reuse `compose_runtime()` and `AgentRuntime.adopt_host_conversation()`. Do not add a second identity lifecycle.
- Keep Pax-only imports under `TYPE_CHECKING` in `agent_composition.py`.
- Keep fake-native injection and downstream test extensions under `tests/`.
- Do not add Satyrn-specific names, configuration, or behavior.
- Run worker subagents on `openrouter/deepseek/deepseek-v4.1-flash-1214`. Alternate reviews between that model and `kimi-coding/k3.1-pro`, starting with DeepSeek. The design builder review already used DeepSeek, so the first implementation review uses Kimi.

## Review Focus

- A local or otherwise non-importable extension could fail only after Pax starts: Task 1 proves a clear parent-side error and no child launch.
- A malformed child handoff could silently select the default engine: Task 2 proves an explicit error before native open.
- A resumed native record could skip identity hooks: Task 2 checks before/after ordering across startup, clear, resume, and foreground fork.
- A downstream command could replace a native command: Task 3 proves that duplicate names raise `UserError`.
- A failing contribution hook could leak the configured native wrapper: Task 3 proves that plugin construction runs the engine closer.

---

### Task 1: Launcher Extension Handoff

**Files:**
- Modify: `src/ds4py/agent_cli.py`
- Modify: `src/ds4py/pax_launcher.py`
- Modify: `tests/agent/test_pax_launcher.py`

**Interfaces:**
- Consumes: Existing `agent_cli.main(argv, *, extension=None)` and `run_pax(args)`.
- Produces: `run_pax(args, *, extension: AgentExtension | None = None, argv: Sequence[str] = ()) -> int`; internal factory names in `module:Class` form; JSON argument handoff in the child environment.

- [ ] **Step 1: Write the failing launcher tests**

Add `test_pax_ui_hands_an_importable_extension_to_the_child`. Call `agent_cli.main()` with a top-level test extension and assert a zero child status. Extend the fake child environment record to include `DS4_PAX_EXTENSION_FACTORY` and `DS4_PAX_EXTENSION_ARGV`. Assert the exact class name and original argument list, including a downstream-only flag.

Add `test_plain_pax_removes_stale_extension_handoff`. Pre-seed both environment values, launch without an extension, and assert that both child values are absent. Keep the existing `DS4Settings` assertion unchanged.

Add `test_pax_rejects_a_local_extension_class_before_launch`. Use a function-local extension class, assert status 1 and an error that names the top-level importable no-argument class requirement, and assert that no child argv file exists.

- [ ] **Step 2: Run the launcher tests and verify RED**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_launcher.py -k 'extension or stale_extension'
```

Expected: FAIL because Pax rejects extensions and does not write the new handoff values.

- [ ] **Step 3: Implement parent validation and the environment handoff**

In `agent_cli.py`, pass the original `argv` through `_run_pax()` to `run_pax()` and remove the extension rejection.

In `pax_launcher.py`, derive the factory from `type(extension).__module__` and `__qualname__`. Accept only a top-level class whose module resolves back to the same class. Reject `__main__`, nested classes, and local classes with `Ds4pyError`. Use `json.dumps(list(argv))` for the argument handoff.

Set both child environment values for an extension launch. Remove both for an extension-free launch. Preserve the existing launcher configuration, process arguments, option validation, and signal handling.

- [ ] **Step 4: Run launcher and stock composition tests and verify GREEN**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_launcher.py tests/agent/test_agent_composition.py
```

Expected: PASS, including all pre-existing launcher and stock tests.

- [ ] **Step 5: Commit the launcher handoff**

```bash
git add src/ds4py/agent_cli.py src/ds4py/pax_launcher.py tests/agent/test_pax_launcher.py
git commit -m "feat(pax): hand downstream extensions to the child"
```

### Task 2: Child Runtime Composition and Identity Hooks

**Files:**
- Modify: `src/ds4py/pax_plugin.py`
- Create: `tests/agent/pax_extension_support.py`
- Create: `tests/agent/test_pax_extension.py`

**Interfaces:**
- Consumes: Task 1's factory and JSON argument environment values.
- Produces: Private `_open_runtime(settings, project_dir) -> tuple[AgentRuntime, Callable[[], None], AgentExtension | None]`; a no-argument importable `DownstreamExtension` test adapter that records configuration, session, and identity events.

- [ ] **Step 1: Write the failing child-composition tests**

In `pax_extension_support.py`, define a top-level `DownstreamExtension` with `program = "downstream-agent"`. Add an `--extension-value` parser option. Resolve a second value from `[tool.pax_test]` in the project's `pyproject.toml`. Return both values in its extension configuration.

Override `open_session()` to wrap the default configured session, replace its sampling policy with `SamplingPolicy(temperature=0.125, top_k=7)`, and retain the original closer. Record resolve, open, before-identity, and after-identity events as JSON Lines under the test-owned path in `DS4_TEST_PAX_EXTENSION_EVENTS`. Record the native session ID in identity events. Do not define `configure_pax()` in this task.

In `test_pax_extension.py`, set the two handoff values and load `DS4Plugin` through the existing real Pax `Session` helpers. Dispatch `SessionStart`, complete a prompt, clear twice, resume the saved native record, and fork in the foreground. Assert:

- The resolved configuration contains the CLI value and project value.
- `open_session()` received the same configuration and expected `EngineOpenOptions`.
- The runtime uses the custom sampling policy.
- Every identity change records one before event with the old session ID and one after event with the new ID.
- The resumed record and foreground fork retain the existing Pax/native history behavior.

Add parametrized `test_pax_extension_rejects_an_invalid_argument_handoff`. Cover a missing value, malformed JSON, a JSON object instead of a list, and a non-string list item. Assert `Ds4pyError` before the fake native open boundary is called.

- [ ] **Step 2: Run the child-composition tests and verify RED**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_extension.py
```

Expected: FAIL because the plugin ignores the handoff and composes the default runtime without extension events.

- [ ] **Step 3: Reconstruct and compose the extension in the child**

In `pax_plugin.py`, add a private environment loader. Return `(None, None)` when no factory is present. Otherwise, require a JSON list containing only strings, import the named class, and construct it without arguments. Parse the original arguments through a lazy `agent_cli.parser(extension)` import and call `resolve_extension_config(args, project_dir)` once.

Pass the extension, resolved configuration, and both identity hooks to `compose_runtime()`. Return the extension as the third `_open_runtime()` result and store it on `DS4Plugin` for Task 3. Preserve the current extension-free call and cleanup behavior.

Do not modify `runtime.py`. Its fresh-render and `_restore_record()` paths already own identity hooks.

- [ ] **Step 4: Run extension and existing plugin tests and verify GREEN**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_extension.py tests/agent/test_pax_plugin.py \
  tests/agent/test_pax_launcher.py tests/agent/test_agent_composition.py
```

Expected: PASS, including unchanged plain Pax and downstream stock composition tests.

- [ ] **Step 5: Commit child composition**

```bash
git add src/ds4py/pax_plugin.py tests/agent/pax_extension_support.py tests/agent/test_pax_extension.py
git commit -m "feat(pax): compose downstream runtimes in the child"
```

### Task 3: Pax Commands and Status Contributions

**Files:**
- Modify: `src/ds4py/agent_composition.py`
- Modify: `src/ds4py/pax_plugin.py`
- Modify: `tests/agent/pax_extension_support.py`
- Create: `tests/agent/test_pax_contributions.py`

**Interfaces:**
- Consumes: Task 2's reconstructed `AgentExtension` stored on `DS4Plugin`.
- Produces: `PaxContributions(commands: Sequence[Command] = (), status_segments: Sequence[StatusSegment] = ())` and runtime-checkable `PaxAgentExtension.configure_pax(host, runtime) -> PaxContributions`.

- [ ] **Step 1: Write the failing contribution tests**

Add `configure_pax()` to the test `DownstreamExtension`. Return one `Command` named `downstream` whose result includes the resolved CLI value, plus one status callable that returns `downstream ready`.

Write `test_downstream_pax_contributions_extend_native_commands_and_status`. Load the real plugin and assert that `/downstream` coexists with `/compact`, `/context`, `/engine`, and `/interrupt`. Run the command and assert its result. Assert that the native ds4 segment remains first and the downstream segment returns `downstream ready`.

Write `test_downstream_pax_command_cannot_replace_a_native_command`. Make the test extension return a command named `context` for a distinct CLI value and assert `UserError` with the duplicate name.

Write `test_pax_contribution_failure_closes_the_configured_engine`. Make `configure_pax()` raise for a distinct CLI value and assert that plugin construction propagates the error and records the configured-session close event.

Keep a stock-only test extension without `configure_pax()` in the launcher or composition tests. Its existing tests must remain unchanged and green.

- [ ] **Step 2: Run the contribution tests and verify RED**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_contributions.py
```

Expected: FAIL because the public contribution types and plugin merge behavior do not exist.

- [ ] **Step 3: Implement the optional contribution protocol and plugin merge**

Add `PaxContributions` and `PaxAgentExtension` to `agent_composition.py` with the exact interface above. Use `runtime_checkable` for structural detection. Import `Command`, `PluginHost`, and `StatusSegment` only under `TYPE_CHECKING`.

During `DS4Plugin` initialization, call `configure_pax()` once when the reconstructed extension implements the protocol. Otherwise, use empty contributions. If the hook raises, run the configured engine closer and re-raise.

Append contributed commands and status segments in `get_commands()` and `get_status_segments()`. Detect all duplicate command names and raise `UserError` that lists each duplicate. Never allow a contributed command to replace a native command silently.

- [ ] **Step 4: Run contribution and regression tests and verify GREEN**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_contributions.py tests/agent/test_pax_extension.py \
  tests/agent/test_pax_plugin.py tests/agent/test_agent_composition.py
```

Expected: PASS with no new requirement on stock-only extensions.

- [ ] **Step 5: Commit Pax contributions**

```bash
git add src/ds4py/agent_composition.py src/ds4py/pax_plugin.py \
  tests/agent/pax_extension_support.py tests/agent/test_pax_contributions.py
git commit -m "feat(pax): accept downstream commands and status"
```

### Task 4: Real Subprocess Coverage and Documentation

**Files:**
- Create: `tests/agent/pax_extension_driver.py`
- Modify: `tests/agent/pax_extension_support.py`
- Modify: `tests/agent/test_pax_extension.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: Tasks 1-3's public launcher, child composition, and contribution contracts.
- Produces: Maintained headless and terminal evidence through a real parent driver, launcher, Pax child, packaged plugin loader, and importable downstream extension.

- [ ] **Step 1: Add the real launcher/plugin integration tests**

Create `pax_extension_driver.py` as test support that calls `agent_cli.main(sys.argv[1:], extension=DownstreamExtension())`. Add deterministic fake-native `sitecustomize` support under `tests/`; do not add a production fake-engine switch.

Add a portable headless test that runs the driver with `--ui pax --non-interactive --prompt hello --extension-value from-cli`. Use a temporary project and Pax home. Assert exit status 0, the scripted answer, the resolved project and CLI values, custom session construction, contribution setup, and startup identity events from the JSON Lines record.

Add a Linux PTY test with the existing `running_terminal()` helper. Start the real driver without `--non-interactive`. Assert that Pax reports five ds4 plugin commands, the downstream status appears, `/downstream` returns the configured value, and a prompt produces the scripted answer. Reload the ds4 plugin and assert that the downstream command and status return with the new runtime. Then check that `/new` records balanced identity hooks and `/exit` returns status 0. Reap the child through the existing helper on failure. Skip only this PTY scenario on macOS for the already documented harness limits; keep the headless test portable.

These are integration coverage tasks after Tasks 1-3. If they expose a behavior gap, add a focused failing regression before changing production code.

- [ ] **Step 2: Run the real subprocess tests**

Run:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q tests/agent/test_pax_extension.py
```

Expected: PASS through the real launcher and plugin child. Fake-native evidence proves composition and lifecycle only, not live inference.

- [ ] **Step 3: Document downstream Pax support**

Update `README.md`'s experimental Pax section. State that downstream `AgentExtension` classes work with `--ui pax` when they are top-level, importable, and constructible without arguments. Explain that configuration is resolved in the child from the original invocation and project directory.

Document the optional `PaxContributions` and `PaxAgentExtension.configure_pax()` contract. State that stock-only extensions need no new method. Note that direct internal `ds4py.pax_entrypoint` launches do not reconstruct downstream extensions without the launcher environment. Retain all existing experimental and single-session limits.

- [ ] **Step 4: Run the complete verification gates**

Run the focused agent/Pax suite:

```bash
devenv shell -- uv run --frozen --extra agent pytest -q \
  tests/agent/test_pax_launcher.py tests/agent/test_pax_extension.py \
  tests/agent/test_pax_contributions.py tests/agent/test_pax_plugin.py \
  tests/agent/test_agent_composition.py tests/agent/test_noninteractive.py
```

Run the complete static gate:

```bash
devenv shell -- uv run --frozen --extra agent prek run --all-files --show-diff-on-failure
```

Run the portable regression suite:

```bash
devenv shell -- uv run --frozen --extra agent pytest -m "not build and not live" -q
```

Expected: all commands exit 0. Do not claim native inference or live replay parity from these checks.

- [ ] **Step 5: Commit integration coverage and documentation**

```bash
git add tests/agent/pax_extension_driver.py tests/agent/pax_extension_support.py \
  tests/agent/test_pax_extension.py README.md
git commit -m "test(pax): cover downstream extensions in the child"
```

## Completion Handoff

After all tasks pass, use the requested alternating review models and run the author-side `pr-review-loop`. Address accepted findings, rerun the complete static gate and portable suite after code changes, push `feat/pax-agent-extensions`, and open a pull request that closes #58. Record the evidence head and remaining fake-native and PTY limits in the pull request.
