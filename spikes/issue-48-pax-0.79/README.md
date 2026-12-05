# Pax 0.79 integration spike

This spike hosts one ds4 `AgentRuntime` through Pax 0.79.0. It keeps ds4 native parsing, KV state, compaction, and lifecycle ownership. The design and evidence matrix are in `docs/specs/2026-12-05-pax-integration-design.md`.

## Files

- `plugin.py` implements the `ds4:` model provider and Pax lifecycle hooks.
- `run_pax.sh` launches the full plugin in an isolated Pax configuration.
- `run_plugin.py` exercises the plugin without a terminal.
- `ui_probe.py` drives the real Pax terminal through a pseudo-terminal.
- `fake_runtime.py` supplies deterministic native behavior for the terminal probe.
- `../pax79/` contains the earlier bare-agent smoke test.

The launcher disables background session naming and sets both `run.code_mode=false` and `run.speculative_code_mode=false`. It also uses `--minimal` to exclude Pax compaction, background tasks, and web sessions. These limits prevent concurrent agents from sharing one native ds4 session.

## Bare-agent smoke test

The bare-agent path loads no Pax plugins. It checks native model and tool compatibility, but it does not prove full lifecycle integration.

Run these commands from the repository root:

```bash
devenv shell
REPO_ROOT=$PWD
rm -rf /tmp/ds4-pax-minimal
mkdir -p /tmp/ds4-pax-minimal
printf 'hello from ds4\n' >/tmp/ds4-pax-minimal/hello.txt
cd /tmp/ds4-pax-minimal
PYTHONPATH="$REPO_ROOT/spikes/pax79" \
  uv run --project "$REPO_ROOT" --frozen --extra agent \
  pax -a ds4_agent:agent -p 'read hello.txt'
```

A successful run prints `Native tool round complete.`

## Headless probe

Run this command from the repository root:

```bash
devenv shell
uv run --frozen --extra agent python spikes/issue-48-pax-0.79/run_plugin.py
```

The probe covers streaming text, streaming thinking, shared step persistence, `/new`, valid-KV resume, truncated rewind, foreground fork, cancellation, and fresh-runtime resume. It creates temporary data under `/tmp/ds4-issue-48-plugin`.

A successful run ends with:

```text
FULL PLUGIN PROBE PASSED
```

## Terminal probe

Run this command from the repository root:

```bash
devenv shell
uv run --frozen --extra agent python spikes/issue-48-pax-0.79/ui_probe.py
```

The probe starts the real Pax UI with the fake native engine. Each run creates a fresh temporary workspace and isolated Pax configuration/state, shared by the parent and child probes, and explicitly trusts only that fixture workspace. It covers streaming, a native `write_file` round, `/new`, `/resume`, Escape interruption, and fresh-process resume. Cancellation checks read only the current run's fresh logs. The success line reports that run's terminal transcript path.

A successful run ends with:

```text
REAL PAX UI PROBE PASSED
```

## Manual native run

Set `DS4_MODEL` and `DS4_LIB` to a local model and a current native library. Then run:

```bash
devenv shell
DS4_MODEL=/path/to/model.gguf DS4_LIB=/path/to/libds4.so \
  spikes/issue-48-pax-0.79/run_pax.sh
```

Use `DS4_PROJECT_DIR` to select a workspace. Use `DS4_BACKEND` or `DS4_CTX` for non-default engine settings. Pass Pax arguments such as `--resume` to the launcher.

The native run is blocked in the recorded spike environment. The available `libds4.so` files do not expose the current `ds4_engine_is_mellum` ABI probe. This is a native prerequisite, not a Pax integration failure.

## Fake-native manual run

If you want to inspect the terminal without a model, run:

```bash
devenv shell
DS4_FAKE_ENGINE=1 spikes/issue-48-pax-0.79/run_pax.sh
```

The launcher stores Pax configuration and state under `${XDG_CACHE_HOME:-$HOME/.cache}/ds4-pax-issue-48`. Set `DS4_PAX_HOME` to use a different location.
