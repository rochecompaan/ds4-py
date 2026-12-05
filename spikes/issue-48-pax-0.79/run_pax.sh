#!/usr/bin/env bash
# Launch the issue-48 ds4 plugin in an isolated Pax configuration.
set -euo pipefail

SPIKE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SPIKE_DIR}/../.." && pwd)"
PAX_HOME="${DS4_PAX_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/ds4-pax-issue-48}"
export DS4_PAX_HOME="${PAX_HOME}"
export XDG_CONFIG_HOME="${PAX_HOME}/config"
export XDG_STATE_HOME="${PAX_HOME}/state"
PLUGIN_DIR="${XDG_CONFIG_HOME}/pydantic-ai-pax/plugins"
mkdir -p -- "${PLUGIN_DIR}" "${XDG_STATE_HOME}"
cp -- "${SPIKE_DIR}/plugin.py" "${PLUGIN_DIR}/ds4.py"
export PYTHONPATH="${REPO_ROOT}/src:${SPIKE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${DS4_PROJECT_DIR:-}" ]]; then
  mkdir -p -- "${DS4_PROJECT_DIR}"
  cd -- "${DS4_PROJECT_DIR}"
fi

# Never run a second naming agent or fold ds4's tools into Pax code mode.
uv run --project "${REPO_ROOT}" --frozen --extra agent \
  python -c 'from pydantic_ai_pax.config.settings_store import SettingsStore; settings = SettingsStore(); settings.set("sessions.naming", False); settings.set("run.code_mode", False); settings.set("run.speculative_code_mode", False)'

# DS4_MODEL, DS4_CTX, DS4_BACKEND, and DS4_LIB configure the native engine.
# --minimal excludes Pax compaction, background tasks, and multiple web sessions.
# Code mode is a setting, so the launcher disables it explicitly above.
# Extra arguments are passed to Pax, for example --resume or -p 'prompt'.
exec uv run --project "${REPO_ROOT}" --frozen --extra agent \
  pax --minimal -x ds4 -m ds4:current "$@"
