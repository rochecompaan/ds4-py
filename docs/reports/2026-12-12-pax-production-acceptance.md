# Pax production acceptance

Date: 2026-12-12
Issue: #54
Code under native acceptance: `78e45e9f02c92098254afa66af2af862f470a21d`
Base: `859afe5` (`feat/pax-experimental-frontend`)
Native source: `e01984283296777e11aacfb2161dd1e65237e92b`

## Verdict

The #54 acceptance gates pass with Pax still experimental and opt-in. The stock
frontend remains the default. This is not a dogfood result or approval to change
that default; #55 owns that decision.

Fake-native packaged-session and real-PTY tests cover terminal behavior. Native
runs below separately cover inference, tools, persistence, replay, compaction,
and cancellation. A fake-engine PTY pass is not presented as native terminal
acceptance.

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
| Qwen model | `/home/roche/projects/satyrn/models/Qwen3.8-27B-Q4_K_M.gguf`; 16,810,714,464 bytes; mtime 2026-11-09T21:48:43+02:00 |
| Bonsai model | `/home/roche/projects/satyrn/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`; 6,232,818,944 bytes; mtime 2026-12-01T09:15:43+02:00 |
| Context | 32,768 tokens for both native live tests and all Qwen replay/compaction checks |
| Sampling | Temperature 0 and seed 1 for replay; the live test passes `--seed 1` |

The manifest is `/tmp/ds4-pax-production-qwen/libds4.abi.json`. Its recorded
library and header hashes were checked before the native runs.

## Maintained conformance evidence

The new tests exercise the installed plugin and real Pax boundaries:

- `tests/agent/test_pax_plugin.py`: real Pax sessions, stock agents, streaming
  text and thinking, native tools, rejected images, `/new`, `/clear`, valid
  resume, truncated rewind, foreground fork, cancellation, and one terminal
  recorder/snapshot.
- `tests/agent/test_pax_terminal.py`: the real `ds4py --ui pax` launcher and Pax
  terminal through a PTY, with test-child-only fake-native injection. Covers
  startup, tools, commands, cancellation, `/compact`, reload, and cleanup after
  terminal assertion failure.
- `tests/agent/test_pax_commands.py`: context, engine, usage, active-turn
  interruption, compaction synchronization, and commit-failure recovery.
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

Run from the Python worktree in `devenv shell`:

```bash
DS4_LIB=/tmp/ds4-pax-production-qwen/libds4.so \
DS4_TEST_MODEL=/home/roche/projects/satyrn/models/Qwen3.8-27B-Q4_K_M.gguf \
DS4_TEST_CTX=32768 DS4_TEST_TOKENS=1024 DS4_TEST_TIMEOUT=900 \
uv run --frozen --extra agent pytest -q -rs tests/live/test_pax_native.py \
  --basetemp=/tmp/ds4-pax-production-qwen/live-qwen-final-78e45e9

DS4_LIB=/tmp/ds4-pax-production-qwen/libds4.so \
DS4_TEST_MODEL=/home/roche/projects/satyrn/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
DS4_TEST_CTX=32768 DS4_TEST_TOKENS=1024 DS4_TEST_TIMEOUT=900 \
uv run --frozen --extra agent pytest -q -rs tests/live/test_pax_native.py \
  --basetemp=/tmp/ds4-pax-production-bonsai/live-78e45e9
```

| Run | Result | Native event evidence | Artifacts |
| --- | --- | --- | --- |
| Qwen 3.8, 32K | `1 passed in 530.55s` | 282 `Token`, 202 thinking and 67 text `TextDelta` events; 199 thinking and 4 text Pax part deltas; real write/read round trip; nonempty KV; save record 4,182 tokens | `live-qwen-final-78e45e9/test_pax_native_tools_and_pers0/` |
| Bonsai, 32K | `1 passed in 174.53s` | 265 `Token`, 185 thinking and 67 text `TextDelta` events; 182 thinking and 4 text Pax part deltas; real write/read round trip; nonempty KV; save record 4,163 tokens | `/tmp/ds4-pax-production-bonsai/live-78e45e9/test_pax_native_tools_and_pers0/` |

Each artifact directory contains `pax.stdout`, `pax.stderr`, `pax-home`, and
`workspace/pax-native-output.txt`. The persisted snapshots contain both the
`write_file` call and its `ToolReturnPart`, followed by `read_file` and its
return. The tests no longer look for the stock frontend's `tool_effects` file.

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

The final manual/threshold/cancellation run used
`/tmp/ds4-pax-production-qwen/native_compaction_cancel.py` with the same model,
library, backend, 32K context, temperature 0, and seed 1:

```bash
cd /tmp/ds4-pax-production-qwen/workspace
DS4PY_HOME=/tmp/ds4-pax-production-qwen/compaction-run9/home \
uv run --project /home/roche/projects/satyrn/ds4-py/.worktrees/pax-production-acceptance \
  --frozen --extra agent python \
  /tmp/ds4-pax-production-qwen/native_compaction_cancel.py
```

Results in `/tmp/ds4-pax-production-qwen/compaction-run9/run.log`:

1. A pre-compaction prompt succeeded.
2. Manual compaction reduced the transcript from 3,434 to 3,176 tokens, dropped
   six messages, generated a 100-token native summary, and saved a snapshot
   exactly equal to runtime messages.
3. A continuation after that save succeeded.
4. A long prompt followed by another request emitted
   `compaction_finished(reason="threshold", outcome="compacted")`. The continued
   response succeeded and the 29,684-token save matched native/runtime history.
5. Mid-generation cancellation raised `CancelledError` and left
   `AgentRuntime.status == "interrupted"`.
6. `AFTER_CANCEL_OK` succeeded. The final coherent save contained 2,693 tokens.

Response-reserve compaction was tested separately with
`/tmp/ds4-pax-production-qwen/native_reserve.py` and a 29,320-word prompt:

```bash
cd /tmp/ds4-pax-production-qwen/workspace
DS4PY_HOME=/tmp/ds4-pax-production-qwen/reserve3/home \
uv run --project /home/roche/projects/satyrn/ds4-py/.worktrees/pax-production-acceptance \
  --frozen --extra agent python \
  /tmp/ds4-pax-production-qwen/native_reserve.py
```

Decoding reached the native reserve boundary, emitted
`compaction_finished(reason="reserve", outcome="compacted")`, resumed the same
response, and returned `NATIVE_RESERVE_OK`. The matching save contained 32,526
tokens. Log: `/tmp/ds4-pax-production-qwen/reserve3/run.log`.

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
- `reserve/run.log` rejected a 33,593-token initial prompt and `reserve2/run.log`
  finished at 32,762 tokens without reaching reserve. Neither counts as reserve
  evidence. `reserve3/run.log` is the passing response-reserve run.

## Not run or not approved

- No inference-quality or bakeoff benchmark was run; native acceptance is not a
  quality comparison.
- No native interactive PTY session was used. PTY conformance is fake-native;
  live native coverage is headless or directly through `AgentRuntime`.
- No human dogfood period was performed. Making Pax the default remains #55.
- Existing ds4 session migration, HTTP proxying, rolling context paging,
  background execution, and concurrent native sessions remain out of scope.
- Bonsai is a live tools/persistence regression only; the replay, compaction,
  and cancellation matrix above was run with Qwen.
