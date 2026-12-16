# Pax integration design

Date: 2026-12-05
Issue: #48
Status: Hosted runtime, experimental frontend, and #54 production acceptance implemented; #55 dogfood pending

The later [production acceptance report](../reports/2026-12-12-pax-production-acceptance.md)
supersedes this spike document's pending native gates and records the remaining
experimental limits.

## Decision

Proceed with a bounded Pax integration. Pax can own the terminal and conversation head while ds4 owns the native engine and its state. Maintained fake-engine regressions drive a real Pax `Session` with its stock `Agent`, including Pax's plain persistence capability. Interactive terminal behavior remains outside the automated evidence.

This decision does not approve a full TUI migration. A Bonsai CUDA smoke test passed native startup, text generation, two fresh-process continuations, and a write/read tool round. Live cancellation, compaction, deterministic replay parity, and interactive terminal behavior still require validation before migration.

The production source now includes the 0.79 dependency pins, retry-provenance fixes, hosted run adapter, conversation adoption, packaged plugin, opt-in launcher, and maintained fake-engine regression tests. The spike launchers and terminal probes remain evidence only; they are not part of the production package.

## Version compatibility

| Component | Before the spike | Spike target | Result |
| --- | --- | --- | --- |
| Pax | Not installed | 0.79.0 | Real `Session` fake-engine regressions passed |
| Harness | 0.59.0 | 0.79.0 | Portable suite passed |
| Pydantic AI | 2.59.0 | 2.79.0 | Portable suite passed |

Pax 0.79.0 requires Harness 0.79.0 and Pydantic AI 2.79.0. The `agent` extra now pins both Pax packages to 0.79.0. `uv.lock` resolves the matching Pydantic AI release.

The public `pydantic_ai.models.ModelRequestContext` import still works. The upgrade changed instruction extraction, streamed-response finalization, retry parts, and file offsets. The ds4 adapter and regression tests now cover those contracts.

## Component ownership

- Pax owns terminal rendering, input, plugins, the conversation list, and the current conversation head.
- Pydantic AI owns the agent loop and tool execution.
- Under the Pax `coder` profile, Pax supplies filesystem, shell, edit/write, LSP, ask-user, skills, and truncation capabilities in place of ds4's `DS4FileSystem`, `DS4ShellJobs`, `AskUser`, `Shell`, `Skills`, and `ToolOutputLimits`; consequently ds4 edit-repair hints and session-scoped shell-job cleanup do not run under Pax.
- `DS4Model` owns native parsing, sampled-token replay, and model streaming.
- `AgentRuntime` owns session identity, native KV state, compaction, cancellation, and lifecycle state.
- The Pax conversation UUID is also the ds4 session ID.

KV means the native model's key-value cache. A native save record links that cache to the exact conversation history. ds4 reuses native state only when the host conversation matches that record.

## Hosted run adapter

`AgentRuntime.run()` delegates to `AgentRuntime._run_hosted()`. The adapter calls `runtime.components.agent` instead of keeping a second agent loop. Existing CLI and compaction behavior therefore uses the same integration path as Pax.

`runtime.hosted_capabilities(store)` adds one plain Harness `StepPersistence` recorder over a delegating store. Pax persistence and ds4's recorder have the same capability class, `id`, and `capture_frontier`; Pydantic AI merges them within a layer, with ds4's delegating store retained last and writing through to the same host store. Intermediate events and snapshots write immediately. The store holds only the terminal event until the outer finalizer, so toolset-exit failure or cancellation replaces a tentative success rather than leaving contradictory terminal records. This is one recorder, not an independent second persistence stream. The hosted capabilities also add the run wrapper that synchronizes runtime status, messages, events, native usage, and failures. The caller must omit the runtime's ordinary persistence capability.

`begin_hosted_turn()` registers the current outer task. A host using its own stock `Agent` awaits `end_hosted_turn(outcome=..., error=...)` after `Agent.run` and all its toolsets have exited; completion, failure, and cancellation use their corresponding explicit outcomes. `AgentRuntime.run()` and ds4's composed agent retain their own outer-run finalization boundary. `runtime.cancel()` signals native work and cancels the registered task. Native stream cleanup also handles direct cancellation of the outer Pax task and clears the worker cancellation flag.

At completion, `_run_hosted()` adopts the agent result's exact `all_messages()`. It then mirrors the native-binding view through `result._state.message_history`. Pydantic AI 2.79 has no public setter for that state. The full-plugin resume tests cover this isolated private compatibility seam.

## Conversation adoption

`adopt_host_conversation()` handles every startup and conversation change:

1. If a native save record exists, load it with the existing `switch()` path.
2. If the saved native messages equal the Pax messages, keep the native tokens and KV state.
3. If the record is missing or the messages differ, reset native state.
4. Keep the Pax messages and let the next model request render and prefill them.

A completed Pax turn first awaits `end_hosted_turn(outcome="completed")`, then calls `runtime.save()`. This writes the native save record and moves the ds4 session artifacts when the Pax conversation ID changes. Failed and cancelled turns pass their error to `end_hosted_turn()` and do not create a completed native save record.

## Experimental frontend

`ds4py --ui pax` selects the packaged frontend; omitting `--ui` keeps the stock prompt-toolkit TUI. The launcher writes a trusted `ds4py.pax_plugin:DS4Plugin` declaration into an isolated Pax configuration and starts `python -m ds4py.pax_entrypoint --minimal -x ds4 -m ds4:current`. It does not copy a spike plugin or modify `PYTHONPATH`.

`DS4_PAX_HOME` overrides the default `${XDG_CACHE_HOME:-$HOME/.cache}/ds4py/pax` location. Pax configuration, host conversations, and native save records stay together under that root. The launcher passes the existing native model, engine, sampling, tool-profile, request-limit, read-only, and system settings to the plugin. It rejects token traces, prefix files, rolling context paging, and `--trust-project-settings`, because the trusted plugin declaration already fixes the plugin and Pax project settings stay out of scope.

Maintained tests drive the packaged plugin through a real Pax `Session` and stock `Agent`. They cover a completed prompt with one recorder and one terminal event, plus removal of a rejected image submission followed by a successful text turn. Launcher tests replace the child interpreter and check the real argv, environment, isolated configuration, disabled features, prompt forwarding, dash-leading prompts, Ctrl-C and interrupt handling, and exit status; the launcher never resolves `pax` from `PATH`. These are fake-native integration tests, not live inference or terminal acceptance.

## Lifecycle conformance

| Case | Evidence | Result |
| --- | --- | --- |
| Startup | `test_stock_pax_session_finalizes_hosted_turn_at_host_boundary` and `test_packaged_plugin_completes_a_real_pax_turn_with_one_recorder` | A real Pax `Session` with a stock `Agent` adopted `ds4:current` and completed a turn through the hosted API and packaged plugin |
| Streaming text | `test_packaged_plugin_covers_stream_tools_and_conversation_lifecycle` asserts the text deltas. The packaged PTY test covers terminal streaming | Pax received `TextPartDelta` events |
| Streaming thinking | `test_packaged_plugin_covers_stream_tools_and_conversation_lifecycle` asserts the thinking deltas; the packaged PTY test covers terminal streaming | Pax received `ThinkingPartDelta` events |
| Native tool calls | `test_packaged_plugin_covers_stream_tools_and_conversation_lifecycle`, the packaged PTY test, the portable agent suite, and the Bonsai live smoke | Real Pax `write_file` and `read_file` calls created and returned the requested file |
| Images | Hosted test, `test_plugin_discards_only_the_rejected_image_submission`, and persistent-host probe | ds4 rejected input before native writes; the packaged plugin removed only the rejected submission and later text passed; the probe also passed fresh resume |
| Cancellation | Hosted tests, `test_packaged_pax_pty_streams_cancels_and_exits`, and the native `bench/pax_native_acceptance.py compaction-cancel` scenario | Native generation stopped and the runtime became `interrupted` |
| Context-reserve compaction | Native `bench/pax_native_acceptance.py reserve` run recorded in `docs/reports/2026-12-12-pax-production-acceptance.md`, plus the portable reserve and compaction suites | One `ReserveReached`, one reserve compaction, success, and the output marker; `bafb0c6` |
| `/new` and `/clear` | `test_packaged_plugin_covers_stream_tools_and_conversation_lifecycle` and the packaged PTY test | Pax changed the UUID and ds4 cleared messages and native tokens |
| Resume with valid KV | Packaged hosted tests, the packaged PTY test, and the fresh-process PTY continuation in `tests/live/test_pax_native.py` | Exact messages and native tokens loaded before the next turn |
| Resume with missing KV | `test_adopt_missing_or_stale_native_save_forces_fresh_render` | ds4 kept host history and reset native state for full prefill |
| Resume with stale KV | Same test | ds4 rejected the mismatched native record and reset native state |
| Interrupted turn | Hosted tests | The outer task ended, native work drained, and no stale cancel flag remained |
| Rewind | `test_packaged_plugin_covers_stream_tools_and_conversation_lifecycle` (committed-history truncation, the same boundary Pax's rewind menu uses) | Pax kept the truncated head and ds4 reset native state |
| Foreground fork | `test_packaged_plugin_covers_stream_tools_and_conversation_lifecycle` (full `Session.fork()`) | Pax copied history under a new UUID and ds4 reset native state |
| Live tool-set changes | `/plugins reload ds4` in the packaged PTY test (fake native) and in `tests/live/test_pax_native.py` (real native) | Pax rebuilds the plugin and the native capabilities together after reload |
| Live Bonsai CUDA smoke | Bonsai source `2160d37b106e901b81ca3fc1659f2800bd4cab1d`, RTX 3090/sm_86, 16K context | Three prompts passed: exact text, arithmetic after `--continue`, and write/read after another `--continue` |

The final whole-branch validation runs the portable suite with native-build and live-service tests deselected, plus the static gate. This document does not pin a transient passing-test count.

## Disabled Pax features

The experimental launcher uses `--minimal`. This excludes Pax compaction, sub-agent task control, and multiple web sessions. ds4 native compaction remains active.

The launcher sets `sessions.naming=false` in its isolated Pax configuration. Automatic naming must not run a second agent on the single native ds4 session. It also sets `run.code_mode=false` and `run.speculative_code_mode=false`. Code mode is a setting, not a plugin excluded by `--minimal`; disabling it keeps Pax's `WorkspaceCodeMode` from folding ds4's tools into `run_code`.

Background fork execution remains disabled. The proven foreground fork copies host history and starts a fresh native render. Concurrent execution on one `DS4Model` remains outside the design.

## Required follow-up work

1. **Remaining native live gate:** Run streaming, thinking, cancellation, compaction, and deterministic replay checks with a local model. The Bonsai smoke already covered native startup, text generation, fresh-process continuation, and tool calls.
2. **Native commands and status:** Map ds4 compaction, context, interruption, token usage, and engine errors to Pax commands and status displays.
3. **Capability reload:** Rebuild the Pax agent and native capabilities together after a tool-set change. Do not mutate only one side.
4. **Conformance automation:** Convert the PTY probe's terminal assertions into a maintained integration test with a fake native engine.
5. **Public history setter:** Replace `result._state.message_history` when Pydantic AI exposes a supported way to synchronize the host head.
6. **Migration decision:** Review the live native evidence before replacing the existing TUI.

## Scope limits

The spike does not add an HTTP proxy. It does not replace ds4 native compaction with Pax summarization. It does not support multiple live native sessions or background tasks on one engine.

The automated probes use the fake native engine. They prove the Pax and Pydantic AI integration boundary. The separate Bonsai smoke proves basic live generation, continuation, and tool execution, but it does not prove inference quality, deterministic live replay parity, or the remaining native lifecycle cases.
