# Agent guide

The agent interface connects ds4py to the Pydantic AI harness. It provides
workspace tools, extension capabilities, saved sessions, an interactive shell,
and token traces.

## Install the dependencies

Install the core package and the agent extra from the repository root:

```bash
uv sync --extra agent
```

The extra pins `pydantic-ai-harness[cli]==0.79.0` and installs prompt-toolkit.
The core engine, `ds4py raw`, `ds4py build`, and `ds4py check` do not import the
harness or prompt-toolkit. Use `uv sync` without the extra for those commands.

This branch temporarily installs Pax from a Git backport of the conversation
lifecycle contract. A uv project that consumes this branch must keep the
backport's development workspace from replacing released Harness and Pydantic
AI packages. Add this setting to the consumer's root `pyproject.toml`:

```toml
[tool.uv]
no-sources-package = [ "pydantic-ai-harness", "pydantic-ai-slim" ]
```

Remove the setting when the agent extra returns to a released Pax version.

## Start an interactive session

Run this command from the workspace that the agent can access:

```bash
uv run --extra agent ds4py \
  --model /absolute/path/ds4f-q2.gguf \
  --backend cpu
```

The current directory is the workspace root. The default thinking mode is
`high`. Use `--think`, `--think-level`, `--think-max`, or `--nothink` to select
a different mode before the session starts.

The interactive editor uses these keys:

- Press Enter to submit the prompt.
- Press Escape and then Enter to insert a newline.
- Press Ctrl-C to cancel the active model round.
- Press Ctrl-D to exit.

The footer shows the session, token use, and current state. Slash completion
lists the available commands.

## Run one prompt

A noninteractive run needs `--prompt` or `--prompt-file`:

```bash
uv run --extra agent ds4py \
  --model /absolute/path/ds4f-q2.gguf \
  --backend cpu \
  --non-interactive \
  --prompt "Summarize the failing test" \
  --trace /tmp/ds4py-prefill.jsonl
```

The runner saves the session in a `finally` block. This preserves run records
for success, interruption, and failure. The process prints the model response
and returns a nonzero status when the run fails.

## Control workspace access

The base agent runs tools without approval prompts in interactive and
noninteractive modes. There is no `--yolo` flag. An extension or plugin can add
its own approval capability and define its prompts and denial behavior.

If the agent must not mutate files or run commands, pass `--read-only`:

```bash
uv run --extra agent ds4py \
  --model /absolute/path/ds4f-q2.gguf \
  --read-only
```

Without `--read-only`, shell commands can have side effects. Use a sandbox when
needed.

Use `--tool-profile auto|native|pi` to select the set of tools available to the
model. The `auto` profile selects Pi tools for Hermes models while the profile
comparison is pending. It keeps native tools for other model families.

The `native` profile exposes the standard ds4py tools. The `pi` profile exposes
only `read`, `bash`, `edit`, and `write`. Pi mode omits `ask_user`, skills tools,
background command tools, and `read_tool_result`. With `--read-only`, Pi mode
exposes only `read`.

## Store and restore sessions

`DS4PY_HOME` selects the storage directory. The default is `~/.ds4py`. The
directory contains native libraries and saved sessions:

```bash
export DS4PY_HOME=/absolute/path/ds4py-home
```

Each session has a directory under `$DS4PY_HOME/sessions/`. It contains the
save record, native payload, step snapshots, and `events.jsonl`.

The interactive shell supports these commands:

- `/save`: Save the current session.
- `/compact`: Summarize older history while idle; rejected during an active run.
- `/switch <prefix>`: Restore the saved session with that unique ID prefix.
- `/new`: Close session state and start a new session.
- `/hints on|off`: Enable or disable programming hints.
- `/exit`: Close session state and exit.

The save operation syncs the native session before it writes files. It writes
the native payload and complete step snapshot before the save record. A
corrupt or incomplete record causes an error instead of an empty session.

A KV cache is the native key-value state for the prompt. `/switch` has two
restore paths:

1. Case 1 loads a valid KV payload. The switch performs no prefill. The next
   request extends the loaded state.
2. Case 2 renders the saved conversation when the payload is absent or
   incompatible. The next request performs a full rebuild prefill.

Both paths bind restored segments to the saved record. Token or key mismatches
cause an error.

## Read token traces

The `--trace` option writes ds4py prefill records as JSON Lines. JSON Lines is
a text format with one JSON object per line. Each record contains the prompt,
sampled token IDs, thinking mode, and round metadata.

The C agent uses its own text trace format. ds4py has strict readers for both
formats. Gate 6 replays the original C traces without translating them. Replay
parses tool calls but never executes tools.

Read [the bake-off guide](../bench/README.md) for the replay command and trace
locations.

## Run the live bake-off

The live suite needs the same `ds4f-q2` GGUF for every phase. The model is
about 81 GB. The documented machine assumption is at least 96 GB RAM.

Set the required paths and the explicit opt-in:

```bash
export DS4_TEST_MODEL=/absolute/path/ds4f-q2.gguf
export DS4_AGENT=/absolute/path/ds4-agent
export POLYGLOT_BENCHMARK=/absolute/path/polyglot-benchmark
export DS4_RUN_BAKEOFF=1
```

Make sure that the benchmark checkout uses commit
`7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f`. Then run the preparation command:

```bash
uv run --extra agent python bench/prepare_bakeoff.py \
  --manifest bench/bakeoff.yaml --check-only
```

If the preparation succeeds, run the complete suite:

```bash
uv run --extra agent pytest tests/live/test_bakeoff.py -m live -vv -s
```

The suite writes `bench/results/bakeoff.json`. All six gates must pass before the
agent bakeoff is live-verified. A guarded skip is not live evidence.

## Milestone limits

Automatic compaction and manual `/compact` are implemented. See the
[development guide](development.md#context-compaction) for persistence semantics
and parity limits. The 50,000-token reminder and remaining persistence commands
remain deferred M4 work; there is no `/strip` command. M5 owns interactive
`/think`, which the shell does not provide.

The runtime has a fork primitive for later milestones. The shell does not expose an
interactive `/fork` command.
