# ds4py

ds4py provides Python bindings and an engine interface for DS4. The optional
agent interface uses Pydantic AI and prompt-toolkit.

## Install

Install the core package:

```bash
uv sync
```

Install the agent interface:

```bash
uv sync --extra agent
```

The core commands do not require the agent dependencies:

```bash
uv run ds4py raw --help
uv run ds4py check --help
uv run ds4py build --help
```

## Start the agent

Start an interactive session in the current workspace:

```bash
uv run --extra agent ds4py \
  --model /absolute/path/ds4f-q2.gguf \
  --backend cpu
```

Run one prompt and write a token trace:

```bash
uv run --extra agent ds4py \
  --model /absolute/path/ds4f-q2.gguf \
  --backend cpu \
  --non-interactive \
  --prompt "Explain this repository" \
  --trace /tmp/ds4py-prefill.jsonl
```

Run an ordered prompt sequence in one runtime and session by putting a
nonempty JSON list of prompts in a UTF-8 file:

```json
[
  "Remember the code word SATYRN-96. Reply with only OK.",
  "What code word did I ask you to remember?"
]
```

```bash
uv run --extra agent ds4py \
  --model /absolute/path/ds4f-q2.gguf \
  --backend cpu \
  --non-interactive \
  --prompt-sequence-file prompts.json
```

The CLI validates the whole file before opening the model and preserves each
prompt's surrounding whitespace. Answers print to stdout in order. The first
failure stops the sequence and returns its status. `--prefix-file` loads once
before the first prompt, and `--trace` covers the whole sequence.
`--prompt-sequence-file` requires `--non-interactive`. It cannot be combined
with `--prompt` or `--prompt-file`. With `--ui pax`, it runs each prompt in one
Pax conversation through sequential session resume.

Read [the agent guide](docs/agent.md) for workspace access, sessions, restore
paths, and storage.

### Experimental Pax frontend

The stock prompt-toolkit interface remains the default. Opt in to Pax explicitly:

```bash
uv run --extra agent ds4py \
  --ui pax \
  --model /absolute/path/ds4f-q2.gguf \
  --backend cpu
```

Run one headless Pax prompt with `--non-interactive --prompt "Explain this
repository"` (or `--prompt-file`). Interactive Pax sessions do not accept an
initial prompt; the launcher rejects `--prompt` and `--prompt-file` without
`--non-interactive`. The Pax frontend accepts the same model,
engine, sampling, tool-profile, request-limit, read-only, and
system-instruction options. It rejects `--trace`, `--prefix-file`,
`--trust-project-settings`, and rolling context paging rather than ignoring
them. Use `--ui stock` or omit `--ui` to
return to the standard interface.

Pax starts with fresh conversation history; it does not import existing ds4
sessions. Use Pax's `/resume` command to continue a Pax conversation. Configuration,
Pax history, and native save records live under
`${XDG_CACHE_HOME:-$HOME/.cache}/ds4py/pax`. Set `DS4_PAX_HOME` to use another
location. The launcher uses Pax's minimal profile and disables automatic
session naming, code mode, and speculative code mode so a second agent cannot
share the native session.

The ds4 plugin adds these commands:

- `/context` shows native token use, the last sync plan, and compaction counts.
- `/compact` performs native compaction, updates Pax to the same history, and
  saves the matching native record.
- `/interrupt` cancels the active turn. It is unavailable between turns; Escape
  remains the normal keyboard interruption.
- `/engine` shows the model, backend, context size, runtime status, and latest
  turn error.

Use Pax's built-in `/usage` for native input, cache-read, output, and summary
token counts. The ds4 status segment reports native context use. Use
`/plugins reload ds4` after changing its configuration: Pax closes the old
runtime and rebuilds the agent with the new native capabilities.

Downstream `AgentExtension` implementations also work with `--ui pax` when the
class is top-level, importable, and constructible without arguments. The
launcher passes the class name and the original command arguments to the Pax
child, and the child resolves `resolve_extension_config()` once from that
invocation and the project directory before opening its custom session.
Stock-only extensions need no Pax-specific method.

To change the capability set at runtime, implement the optional
`CapabilityAgentExtension` protocol with a `compose_capabilities()` method.
`compose_runtime()` passes the hook to the runtime, so the stock and Pax
frontends use the same composition. The hook receives the selected model, the
project directory, and the default `AgentComponents`. It returns the components
that the runtime uses. Rebuild `components.agent` with `Agent(...)` when the
capability list changes.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelInstructions

from ds4py.agent import AgentComponents
from ds4py.model import DS4Model


def compose_capabilities(
    self,
    model: DS4Model,
    project_dir: Path,
    components: AgentComponents,
) -> AgentComponents:
    capability = ModelInstructions(instructions={"*": "Extra rule"}, id="example")
    components.components.append(capability)
    components.hosted_components.append(capability)
    components.agent = Agent(
        model,
        capabilities=components.components,
        instructions=components.instructions,
    )
    return components
```

An extension without `compose_capabilities()` keeps the default composition.
The extension resolves its own policy and inputs before composition.

To contribute Pax commands and status segments, implement the optional
`PaxAgentExtension` protocol with a `configure_pax()` method:

```python
from pydantic_ai_pax.plugins import Command, PluginHost

from ds4py.agent_composition import PaxContributions
from ds4py.runtime import AgentRuntime


def configure_pax(self, host: PluginHost, runtime: AgentRuntime) -> PaxContributions:
    def show(args: list[str]) -> str:
        return "example"

    return PaxContributions(
        commands=[Command(name="example", description="Show an example value", handler=show)],
        status_segments=(lambda: "example ready",),
    )
```

Contributed commands are appended to the native `/context`, `/compact`,
`/interrupt`, and `/engine` commands; a duplicate name raises `UserError`
instead of replacing a native command. Starting
`python -m ds4py.pax_entrypoint` directly does not reconstruct a downstream
extension because the launcher environment is absent; use `--ui pax` through
`ds4py` instead.

Pax remains experimental and opt-in. It supports one native session at a time,
without background execution or rolling context paging. The stock frontend is
still the default. See the [production acceptance report](docs/reports/2026-12-12-pax-production-acceptance.md)
for fake-engine terminal coverage, native Qwen and Bonsai results, and remaining
dogfood limits.

### Compact context

The default agent uses `LLMCompaction` to summarize older history automatically
at 85 percent context use, or earlier to reserve room for a summary. It also
attempts recovery when a tool result or an in-progress response needs room.
Reserve recovery continues the same model response without repeating output.

Use `/compact` with no arguments to compact manually while idle. The command
is rejected during an active run, including while a tool is waiting for an
answer. Manual compaction remains available with a custom automatic context
owner.

Compaction replaces the current stored history with a summary and a verbatim
recent tail, preserving retained message keys and token provenance. Saving
persists that compacted history; older step snapshots still contain removed
history. A valid native KV payload restores without prefill. Save-record v1
and old step snapshot formats are unchanged.

See [the development guide](docs/development.md#context-compaction) for owner
composition, persistence, and limits. Full native inference and live replay
parity remain deferred. There is no `/strip` command, and C's second
nearly-full restored-context `summary_bottom` cutoff and retained-unsummarized-token
path are not implemented; these cases instead use a safe no-op or fail with
state preserved. This is not complete C parity.

## Acceptance

Read [the agent bake-off guide](bench/README.md) for the fixed inputs, machine
requirements, and live commands. The normal test suite does not load a model:

```bash
uv run --extra agent pytest -m "not live and not build"
```

The [design specification](docs/specs/2026-10-21-ds4-py-design.md) defines the
engine and milestone boundaries.
