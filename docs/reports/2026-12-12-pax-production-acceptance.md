# Pax production acceptance

Date: 2026-12-12
Issue: #54
Code under native acceptance:

| Gate | Measured revision | Rebased equivalent on this branch |
| --- | --- | --- |
| Qwen 3.8 and Bonsai 32K headless tools and persistence | `78e45e9` | `993e40a` |
| Fresh-process resume and deterministic replay | `78e45e9` | `993e40a` |
| Native PTY commands and reload | `def2b1d` | `efd2601` |
| Native compaction and cancellation | `83c2c7d` | `7b61928` |
| Bonsai 16K headless tools and persistence | `83c2c7d` | `7b61928` |
| Failing response-reserve baseline | `83c2c7d` | `7b61928` |
| Passing response reserve | `bafb0c6` | `61e40d7` |

These measured revisions predate the branch rebase onto the frontend history at
`345344f` and are not reachable from a ref. Each measured revision differs from
its rebased equivalent only in `docs/specs/2026-12-05-pax-integration-design.md`,
`src/ds4py/agent_cli.py`, `src/ds4py/pax_launcher.py`, and
`tests/agent/test_pax_launcher.py`. These are frontend-branch changes picked up
by the rebase. The reserve fix revisions `b337b67` and `a670020` have rebased
equivalents `a880c52` and `fdccbc6`. The acceptance evidence applies only to the
gate and measured revision named in each row.

Later fixes on the stack changed production code after these runs. The native
evidence here does not cover those later changes. Rerun the gates to extend the
evidence to a later head.
Base: `345344f` (`feat/pax-experimental-frontend`)
Native source: `e01984283296777e11aacfb2161dd1e65237e92b`

## Verdict

The recorded #54 acceptance gates pass at the revisions listed above, with Pax
still experimental and opt-in. The response-reserve compaction gate failed at
`83c2c7d` by looping until its cap; `b337b67` fixed the loop, and the rebuilt
scenario passes natively: one `ReserveReached`, one `compaction_finished(reason="reserve",
outcome="compacted")`, status success, and the output marker present.

The stock frontend remains the default. This is not a dogfood result or
approval to change that default; #55 owns that decision.

Fake-native packaged-session and real-PTY tests cover terminal behavior. Native
runs below separately cover inference, tools, persistence, replay, compaction,
cancellation, commands, and plugin reload. Fake-engine and real-native PTY
evidence are identified separately.

## Reproducible identity

| Item | Identity |
| --- | --- |
| Hardware | NVIDIA GeForce RTX 3090, sm_86, 24,576 MiB |
| Driver | 595.112.07 |
| Native tree | `/home/roche/projects/satyrn/satyrn-agent/.ds4/tree` at `e01984283296777e11aacfb2161dd1e65237e92b` |
| Native build | Linux x86_64, `ds4py build --backend cuda`, `CUDA_ARCH=sm_86` |
| `libds4.so` | 76,742,408 bytes; SHA-256 `7c2f26476064a53faa0994773d0ef0d9ae3ae12603f4c69fac9f3276ca027663` |
| `ds4.h` | SHA-256 `ad2cbeb9d00fc34178bd495b0c2060725959319d7ae918c1b408bb4441dcf45b` |
| `ds4_kvstore.h` | SHA-256 `e6d0e2836385285718436d89292d1052099b7cc9a2c8a1c79d3d59e214d81c3b` |
| Qwen model | `/home/roche/projects/satyrn/models/Qwen3.8-27B-Q4_K_M.gguf`; 16,810,714,464 bytes; SHA-256 `f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d`; mtime 2026-11-09T21:48:43+02:00 |
| Bonsai model | `/home/roche/projects/satyrn/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`; 6,232,818,944 bytes; SHA-256 `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`; mtime 2026-12-01T09:15:43+02:00 |
| Context | Qwen 32,768 tokens; final Bonsai PTY regression 16,384 tokens; earlier Bonsai headless regression 32,768 tokens |
| Sampling | Temperature 0 and seed 1 for replay; the live test passes `--seed 1` |

The manifest is `/tmp/ds4-pax-production-qwen/libds4.abi.json`. Its recorded
library and header hashes were checked before the native runs.

## Maintained conformance evidence

The new tests exercise the installed plugin and real Pax boundaries:

- `tests/agent/test_pax_plugin.py`: real Pax sessions, stock agents, streaming
  text and thinking, native tools, rejected images, `/new`, `/clear`, valid
  resume, truncated rewind, foreground fork, cancellation, and one terminal
  recorder/snapshot.
- `tests/agent/test_pax_pty.py` and `tests/pax_pty_support.py`: the real
  `ds4py --ui pax` launcher and Pax terminal through a PTY, with
  test-child-only fake-native injection. Covers startup, tools, commands,
  `/new`, `/clear`, resume, compaction, Escape cancellation, fresh-process
  continuation, reload, persistence, and cleanup after terminal assertion
  failure.
- `tests/agent/test_pax_plugin.py` and `src/ds4py/pax_status.py`: context,
  engine, usage, active-turn interruption, compaction synchronization, live
  transcript token counts, and commit-failure recovery.
- `tests/agent/test_pax_launcher.py`: opt-in launch, configuration, supported
  options, and error handling.

The PTY reload runs a prompt after `/plugins reload ds4`, proving that Pax builds
a new stock agent and the plugin creates new native capabilities together. No
production fake-engine switch or spike `runtime_override` seam was added.

## Native build and live commands

The native library was rebuilt from the source under test rather than reused
from the Bonsai spike:

```bash
mkdir -p /tmp/ds4-pax-production-qwen
NIXPKGS_ALLOW_UNFREE=1 nix shell --impure nixpkgs#cudaPackages.cudatoolkit -c bash -c '
  set -euo pipefail
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  export CPATH="$CUDA_HOME/include${CPATH:+:$CPATH}"
  cd /home/roche/projects/satyrn/ds4-py/.worktrees/pax-production-acceptance
  export DS4PY_HOME="$PWD/.ds4py-qwen"
  export CUDA_ARCH=sm_86
  devenv shell -- uv run --frozen --extra agent ds4py build \
    --src /home/roche/projects/satyrn/satyrn-agent/.ds4/tree --backend cuda
'
cd /home/roche/projects/satyrn/ds4-py/.worktrees/pax-production-acceptance
cp -L .ds4py-qwen/lib/libds4.so /tmp/ds4-pax-production-qwen/libds4.so
cp "$(dirname "$(readlink -f .ds4py-qwen/lib/libds4.so)")/libds4.abi.json" \
  /tmp/ds4-pax-production-qwen/libds4.abi.json
DS4PY_HOME="$PWD/.ds4py-qwen" \
  devenv shell -- uv run --frozen --extra agent ds4py check
```

The build log is `/tmp/ds4-pax-production-qwen/native-build-e019-fresh.log`.
`ds4py check` validated all 52 required bindings and the known layouts. It
reported that `e0198428` is not a tested header pin; acceptance used the exact
recorded hashes above rather than treating that warning as a pass by itself.

Run from the Python worktree in `devenv shell`. These commands reproduce the
headless tools/persistence rows by selecting that test explicitly:

```bash
DS4_LIB=/tmp/ds4-pax-production-qwen/libds4.so \
DS4_TEST_MODEL=/home/roche/projects/satyrn/models/Qwen3.8-27B-Q4_K_M.gguf \
DS4_TEST_CTX=32768 DS4_TEST_TOKENS=1024 DS4_TEST_TIMEOUT=900 \
uv run --frozen --extra agent pytest -q -rs \
  tests/live/test_pax_native.py::test_pax_native_tools_and_persistence \
  --basetemp=/tmp/ds4-pax-production-qwen/live-qwen-final-78e45e9

DS4_LIB=/tmp/ds4-pax-production-qwen/libds4.so \
DS4_TEST_MODEL=/home/roche/projects/satyrn/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
DS4_TEST_CTX=16384 DS4_TEST_TOKENS=1024 DS4_TEST_TIMEOUT=900 \
uv run --frozen --extra agent pytest -q -rs \
  tests/live/test_pax_native.py::test_pax_native_tools_and_persistence \
  --basetemp=/tmp/ds4-pax-production-bonsai/live-16k-final
```

| Run | Result | Native event evidence | Artifacts |
| --- | --- | --- | --- |
| Qwen 3.8, 32K | `1 passed in 530.55s` | 282 `Token`, 202 thinking and 67 text `TextDelta` events; 199 thinking and 4 text Pax part deltas; real write/read round trip; nonempty KV; save record 4,182 tokens | `/tmp/ds4-pax-production-qwen/live-qwen-final-78e45e9/test_pax_native_tools_and_pers0/` |
| Bonsai, 32K | `1 passed in 174.53s` | 265 `Token`, 185 thinking and 67 text `TextDelta` events; 182 thinking and 4 text Pax part deltas; real write/read round trip; nonempty KV; save record 4,163 tokens | `/tmp/ds4-pax-production-bonsai/live-78e45e9/test_pax_native_tools_and_pers0/` |
| Bonsai, 16K | `1 passed in 183.70s` | Same tools/persistence protocol at the spec-required 16,384 context | `/tmp/ds4-pax-production-bonsai/live-16k-final/test_pax_native_tools_and_pers0/` |

Each artifact directory contains `pax.stdout`, `pax.stderr`, `pax-home`, and
`workspace/pax-native.txt`. The persisted snapshots contain both the
`write_file` call and its `ToolReturnPart`, followed by `read_file` and its
return. The tests no longer look for the stock frontend's `tool_effects` file.

The final real-native PTY runs used `def2b1d` and exercised `/context`,
`/usage`, `/engine`, plugin reload, and post-reload generation:

```bash
DS4_LIB=/tmp/ds4-pax-production-qwen/libds4.so \
DS4_TEST_MODEL=/home/roche/projects/satyrn/models/Qwen3.8-27B-Q4_K_M.gguf \
DS4_TEST_CTX=32768 DS4_TEST_TOKENS=1024 DS4_TEST_TIMEOUT=900 \
uv run --frozen --extra agent pytest -q -rs \
  tests/live/test_pax_native.py::test_pax_native_commands_reload_and_persistence \
  --basetemp=/tmp/ds4-pax-production-qwen/live-qwen-r3-def2b1d

DS4_LIB=/tmp/ds4-pax-production-qwen/libds4.so \
DS4_TEST_MODEL=/home/roche/projects/satyrn/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
DS4_TEST_CTX=16384 DS4_TEST_TOKENS=1024 DS4_TEST_TIMEOUT=900 \
uv run --frozen --extra agent pytest -q -rs \
  tests/live/test_pax_native.py::test_pax_native_commands_reload_and_persistence \
  --basetemp=/tmp/ds4-pax-production-bonsai/live-r3-def2b1d
```

| Run | Result | Native and persistence evidence | Artifacts |
| --- | --- | --- | --- |
| Qwen 3.8, 32K | `1 passed in 223.63s` | Initial `rebuild` prefill 4,272; post-reload `extend` reused 4,398; save 4,463 tokens; two runs each have one `run_completed`; Pax messages exactly equal the complete native snapshot | `/tmp/ds4-pax-production-qwen/live-qwen-r3-def2b1d/test_pax_native_commands_reloa0/` |
| Bonsai, 16K | `1 passed in 172.45s` | Initial `rebuild` prefill 4,271; post-reload `extend` reused 4,447; save 4,513 tokens; two runs each have one `run_completed`; Pax messages exactly equal the complete native snapshot | `/tmp/ds4-pax-production-bonsai/live-r3-def2b1d/test_pax_native_commands_reloa0/` |

Both snapshots contain assistant text responses `native-command-ok` and
`native-reload-ok`. Each artifact directory retains `pax-native-pty.raw`, the
Pax SQLite store, native events, KV payload, save record, and step snapshots.

## Fresh-process resume and deterministic replay

The actual Pax entrypoint resumed a Pax-generated Qwen save in a fresh process:

```bash
HOME=/tmp/ds4-pax-production-qwen/home \
XDG_CACHE_HOME=/tmp/ds4-pax-production-qwen/cache \
DS4_PAX_HOME=/tmp/ds4-pax-production-qwen/pax-home \
uv run --project /home/roche/projects/satyrn/ds4-py/.worktrees/pax-production-acceptance \
  --frozen --extra agent python -m ds4py.pax_entrypoint \
  --resume d33a8fc8-8b8c-4641-b469-acd38b2c9c92 \
  --prompt 'Reply with only SECOND_RESUME_OK'
```

The native `Synced` event selected `extend` with `reused_tokens=4068`,
`prefill_tokens=18`, and `position=4086`; the save then contained 4,108 tokens.
The host messages and native snapshot matched exactly.

Replay used the maintained restore tooling on independent copies of that save:

```bash
DS4PY_HOME=/tmp/ds4-pax-production-qwen/replay/NAME/home \
uv run --frozen --extra agent python bench/restore_check.py restore \
  --session-id d33a8fc8-8b8c-4641-b469-acd38b2c9c92 \
  --metadata /tmp/ds4-pax-production-qwen/replay/NAME.metadata.json \
  --model /home/roche/projects/satyrn/models/Qwen3.8-27B-Q4_K_M.gguf \
  --lib /tmp/ds4-pax-production-qwen/libds4.so \
  --backend cuda --ctx 32768 --tokens 32 --temp 0 --seed 1 \
  --trace /tmp/ds4-pax-production-qwen/replay/NAME.trace.jsonl
```

`NAME` was `a`, `b`, `missing`, and `stale-valid`. All four fresh-process traces
matched the same 32 sampled tokens exactly.

| Case | Follow-up native plan | Prefill | Meaning |
| --- | --- | --- | --- |
| Valid save, process A | `rebuild` | 3,101 | The stock restore harness renders stock system instructions, so it does not claim Pax KV reuse |
| Valid save, process B | `rebuild` | 3,101 | Independent copy produced identical sampled tokens |
| Zero-byte KV | `rebuild` | 3,706 | Missing payload forced full native prefill |
| Internally valid stale host text | `rebuild` | 3,101 | Updated snapshot/record hashes passed storage validation, but the loaded native content hash no longer matched host history |

The actual Pax resume, not the stock restore renderer, provides the valid-KV
`extend` evidence. A deliberately corrupt stale fixture without updated hashes
was also rejected during storage validation; it was not counted as the
internally valid stale test.

## Native compaction and cancellation

The final manual/threshold/cancellation evidence came from the scenario now
maintained in `bench/pax_native_acceptance.py`, with the same model, library,
backend, 32K context, temperature 0, and seed 1. Rerun it from the repository
root:

```bash
DS4PY_HOME=/tmp/ds4-pax-native/compaction-cancel/home \
uv run --frozen --extra agent python bench/pax_native_acceptance.py \
  compaction-cancel --non-interactive \
  --model /home/roche/projects/satyrn/models/Qwen3.8-27B-Q4_K_M.gguf \
  --lib /tmp/ds4-pax-production-qwen/libds4.so --backend cuda \
  --ctx 32768 --tokens 1024 --temp 0 --seed 1
```

Results in `/tmp/ds4-pax-native/compaction-cancel/run.log`:

1. A pre-compaction prompt succeeded.
2. Manual compaction reduced the transcript from 3,956 to 3,891 tokens, dropped
   six messages, generated a 128-token native summary, and saved a snapshot
   exactly equal to runtime messages.
3. A continuation after that save succeeded.
4. A long prompt followed by another request emitted
   `compaction_finished(reason="threshold", outcome="compacted")`. The continued
   response succeeded and the 30,945-token save matched native/runtime history.
5. Mid-generation cancellation raised `CancelledError` and left
   `AgentRuntime.status == "interrupted"`.
6. `AFTER_CANCEL_OK` succeeded. The final coherent save contained 3,940 tokens.

The scenario starts a new session and asserts every response marker and
`AgentRuntime.status`, so an empty or wrong completion fails the gate.

Response-reserve evidence comes from the scenario now maintained as `reserve`.
It starts a new session, compacts a short seed into a summary plus recent
turns, then adds about 3,700 tokens of recent turns that reserve compaction can
drop, and finally sends a prompt sized to leave only `RESERVE_FREE` (768)
tokens of context. The reply must outlast the room left for it and still fit
the turn budget, which is why this mode uses 2048 tokens. Use a fresh output
home:

```bash
DS4PY_HOME=/tmp/ds4-pax-native/reserve/home \
uv run --frozen --extra agent python bench/pax_native_acceptance.py \
  reserve --non-interactive \
  --model /home/roche/projects/satyrn/models/Qwen3.8-27B-Q4_K_M.gguf \
  --lib /tmp/ds4-pax-production-qwen/libds4.so --backend cuda \
  --ctx 32768 --tokens 2048 --temp 0 --seed 1
```

**The maintained reserve gate failed at `83c2c7d`.** The run was capped at three
hours. Its session events contain 28 `ReserveReached` events and 27
`compaction_finished(reason="reserve")` events while only 914 response tokens
were decoded. The first reserve compaction reduced 32,767 to 32,729 tokens;
every later one reported 32,767 → 32,767 with the same 161 generated summary
tokens, so compaction freed nothing and each resumed decode re-entered reserve.
Log: `/tmp/ds4-pax-native/reserve/run.log`; events:
`/tmp/ds4-pax-native/reserve/home/sessions/5490ad7c30d744b8af15a821b3c267d7/events.jsonl`.

The overflow here is one recent 28K-word user message, which compaction keeps
verbatim, so summarizing older turns cannot make room. Two defects followed:
recovery did not detect that it freed no room, and it kept resuming instead of
failing with `ContextExhausted`.

`b337b67` fixes both. `ReserveSettlement.recover` records the live capacity and
position after each recovery and raises `ContextExhausted` when a later
recovery returns to the same pair, because the resumed decode would pause
again with no progress. `test_reserve_recovery_that_frees_no_room_fails_instead_of_looping`
reproduces the old loop as a ten-second timeout and now passes in
milliseconds. The existing zero-sampled-boundary test still passes because its
position advances every cycle.

That loop was the showstopper, not the speed: a 4,096-word prefill measured
57 s on this host, so 28K words alone cannot explain three hours.

The rebuilt scenario closes the gap. `a670020` gives recovery about 3,700
droppable tokens so a reserve compaction can actually free room; `bafb0c6`
fits the reply inside the turn budget. The passing run at `bafb0c6` finished in
75 minutes:

- 1 `ReserveReached`, then 1 `compaction_finished(reason="reserve",
  outcome="compacted")`.
- Status `success`, 400 counted numbers, and `NATIVE_RESERVE_OK` in the output.
- 1,828 decoded tokens and 316 summary tokens; the save restored at 29,845
  tokens.
- Log: `/tmp/ds4-pax-native/reserve5/run.log`; events:
  `/tmp/ds4-pax-native/reserve5/home/sessions/e27ebd4044e747bda51392fb04d617e1/events.jsonl`.

Two earlier attempts on the fix are retained. `reserve2` (2026-12-12 20:19)
proved the loop was gone with one reserve compaction, but its reply exceeded the
1024-token budget. `reserve4` (2026-12-13 21:54) repeated that with a 2048
budget and needed 2,251 tokens. Both failed on scenario sizing, not on reserve
recovery.

## Discarded harness attempts and native-source failure

These outcomes are retained so failed setup work is not mistaken for model
acceptance:

- A preliminary `libds4.so` from upstream Bonsai did not export
  `deepseek4.block_count`; `tests/engine/test_abi.py` correctly rejected it.
  All reported native results use the fresh `e0198428` build above.
- The first fresh-build live run completed native tools and persistence but the
  test looked for a nonexistent `tool_effects` artifact. The test was corrected
  to inspect the actual snapshot tool calls/returns; the final live test then
  passed without changing runtime behavior.
- `compaction-run*` directories before run 9 contain temporary harness API and
  prompt-sizing failures. They did not expose a native regression. Run 9 is the
  passing manual/threshold/cancellation evidence.

## Not run or not approved

- No inference-quality or bakeoff benchmark was run; native acceptance is not a
  quality comparison.
- Native PTY Escape cancellation was not repeated; fake-native PTY covers the
  terminal interruption path and the real-native runtime scenario covers
  native cancellation and recovery.
- The failing reserve run at `83c2c7d` remains in this report as the defect
  evidence. Its replacement passes at `bafb0c6`.
- No human dogfood period was performed. Making Pax the default remains #55.
- Existing ds4 session migration, HTTP proxying, rolling context paging,
  background execution, and concurrent native sessions remain out of scope.
- Bonsai covers live tools/persistence and native PTY commands/reload; the
  replay, compaction, and cancellation matrix above was run with Qwen.
- The interactive Pax PTY tests are skipped on macOS: the macOS PTY harness
  discards a line typed after the second `/resume` and does not show the
  post-reload answer, while the child-banner artifact is not retained. Linux
  runs both tests, and the same skip now applies to the real-native PTY test
  in `tests/live/test_pax_native.py`, which asserts that post-reload answer.
  The native PTY runs recorded here were made on Linux. Recheck the macOS
  harness before depending on it for parity.
