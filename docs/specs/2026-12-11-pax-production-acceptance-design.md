# Pax production acceptance design

Date: 2026-12-11
Issue: #54
Status: Implemented; [native and conformance acceptance evidence](../reports/2026-12-12-pax-production-acceptance.md) recorded

## Intent

Close the remaining production-acceptance gaps while Pax stays an experimental,
opt-in frontend. Prove the packaged plugin through the same Pax boundaries a
user exercises, expose ds4's native state through Pax commands and status, and
collect separate Qwen 3.8 and Bonsai native evidence.

This does not approve making Pax the default. That decision remains in #55.

## Goals

- Cover the lifecycle matrix with maintained fake-native tests at the packaged
  plugin and real terminal boundaries.
- Keep one native runtime, one Pax conversation head, and one coherent terminal
  persistence record across cancellation, compaction, resume, and reload.
- Expose native context, compaction, interruption, usage, and engine errors
  through Pax's own command and status surfaces.
- Exercise Qwen 3.8 at 32768 tokens as the primary native setup and retain a
  Bonsai regression.
- Record exact commands, source and model identities, hardware, results, and KV
  provenance for native acceptance.

## Non-goals and anti-goals

- Do not change the stock frontend default or migrate existing ds4 sessions.
- Do not add an HTTP proxy, a second agent loop, background native sessions,
  Pax summarization, rolling context paging, or a production fake-engine switch.
- Do not copy the spike's `runtime_override` seam into production.
- Do not duplicate low-level hosted-runtime tests that already own a contract.
- Do not treat fake-engine or portable tests as native acceptance.

## Constraints

- Stack on `feat/pax-experimental-frontend` at `859afe5` and preserve #51/#56.
- Keep Pax, Harness, and Pydantic AI at the existing 0.79/2.79 pins.
- Use the public `Conversation.commit_messages()` history-replacement API.
- Keep the isolated Pydantic AI result-history compatibility assignment covered;
  no supported public setter exists in the pinned release.
- Reuse `AgentRuntime` for compaction, cancellation, usage, and native state.
- Keep test-only child-process fake injection outside `src/ds4py`.
- Confirm with the `satyrn-agent` peer immediately before native GPU work.
- Use a fresh native library build whose source identity is recorded with the
  acceptance evidence; do not use the peer's old experimental build as baseline.

## Approaches

### Thin adapters and real Pax boundaries — selected

Add small Pax-facing command/status adapters around the existing runtime. Test
through real `Session`, stock-agent, launcher, plugin-loader, and PTY boundaries.
Use test support to inject fake-native behavior only into test child processes.
Reuse the existing save/restore tooling for native replay evidence.

This keeps production ownership clear and catches integration mistakes without
shipping a test-only runtime override. It requires some subprocess test support,
but that support remains in `tests/`.

### Port the spike runtime override and monolithic probes — rejected

This would be a shorter initial port, but it would ship `DS4_FAKE_ENGINE` and
`runtime_override` production seams and duplicate contracts already covered by
the hosted suite. It would also make the tests prove a different composition
path from the installed frontend.

### Manual native notes without maintained commands — rejected

The native run must be reproducible and inspectable. Existing restore tools and
a documented acceptance runbook provide repeatable commands, exact artifact
paths, and machine-readable evidence without inventing another native engine
driver.

## Maintained conformance

Extend the packaged-plugin tests only where the existing hosted suite does not
already prove the caller-visible contract. Cover streaming text and thinking,
a native tool round, rejected image recovery, startup, `/new`, `/clear`, valid
and fresh-process resume, truncated rewind, foreground fork, cancellation, and
one terminal persistence record. Existing hosted tests retain ownership of
missing/stale KV fallback and low-level terminal-write failures.

Add a PTY test that starts the real `ds4py --ui pax` launcher and real Pax
terminal. A test-only `sitecustomize` loaded in the child installs deterministic
fake-native behavior; the production launcher and plugin contain no fake branch.
The test asserts terminal output and reconciliation for startup, tools, new and
clear, resume, Escape interruption, `/plugins reload ds4`, and fresh-process
continuation. It kills and reaps the child on every failure and retains the raw
terminal transcript as a failure artifact.

## Commands and status

`DS4Status` subscribes to the existing runtime event stream and provides a cheap
synchronous status segment plus context and engine reports. It tracks the last
native sync plan and terminal error while reading token counts directly from the
runtime transcript. It clears stale progress on lifecycle boundaries and
unsubscribes when the plugin closes.

The plugin adds these commands:

- `/context`: native transcript tokens, configured context size, last sync plan,
  and latest compaction counts when available.
- `/compact`: run `AgentRuntime.compact()` while idle. After a real rewrite,
  commit the exact runtime messages to Pax and save the matching native record.
- `/interrupt`: available only during a turn and dispatched immediately through
  `PluginHost.interrupt()`, so Pax still owns outer-task cancellation and TurnEnd.
- `/engine`: model/backend/context/status and the latest engine error.

Pax already provides `/usage`. ds4's `ModelResponse.usage` contains exact native
input, cache-read, output, and summary-token accounting, so the frontend tests
and documentation use that command rather than registering a conflicting one.

A successful `/compact` leaves Pax messages, runtime messages, native tokens,
and the save record describing the same compacted history. If the Pax commit
fails after native replacement, the command re-adopts the unchanged Pax head so
the live runtime falls back to a fresh render instead of retaining a mismatched
KV claim. A save failure is reported; matching live history remains reusable and
an older incompatible save cannot claim KV reuse on a later resume.

## Tool-set reload

Pax owns plugin reload. `/plugins reload ds4` unloads and closes the old runtime,
loads a new plugin and native capabilities, and lets `Session` rebuild its stock
agent from the new capability snapshot. The plugin does not mutate a toolset or
native capability list independently. The PTY test prompts after reload and
checks continued persistence; native acceptance repeats the reload with each
model.

## Native acceptance

Use Qwen 3.8 at `ctx=32768`, fixed seed, and a fresh CUDA library as the primary
run. Retain the Bonsai model at `ctx=16384` as the regression setup. For each,
record model path and SHA-256, native source commit and library SHA-256, ds4-py
head, backend, GPU, driver, context, and exact commands.

The acceptance run covers streaming text/thinking, tools, cancellation, manual
and context-reserve compaction, fresh-process continuation, plugin reload, one
terminal recorder, and context/usage/engine commands. Inspect ds4 events and
save records rather than inferring native behavior from terminal prose.

Use the existing restore/replay tooling on a Pax-generated save to compare exact
sampled-token behavior across fresh processes and to record KV provenance. Test
valid KV, missing payload, and stale/mismatched history separately. Missing or
stale KV must select fresh render/full prefill and must not be reported as
native reuse. Save large logs and traces outside git; commit only the concise
report and hashes.

## Verification and delivery

Run each new behavior test before its implementation and watch it fail for the
intended reason. Then run focused Pax and stock frontend tests, the complete
static gate, and the portable suite. Build and inspect the wheel because the
plugin gains modules. Run native acceptance separately after peer coordination.

Complete local commits, run `pr-review-loop`, push
`feat/pax-production-acceptance`, and open a PR based on
`feat/pax-experimental-frontend`. The PR must link #54 and record both portable
and native evidence. It must not claim that #55's default-front-end decision is
complete.

## Builder decisions

- Command names are `/context`, `/compact`, `/interrupt`, and `/engine`; `/usage`
  remains Pax's built-in command.
- The PTY fake uses `sitecustomize` only in the test child, not a production
  environment switch.
- Native logs are local evidence artifacts; the committed report contains their
  paths, identities, and summarized results, not bulky traces.
