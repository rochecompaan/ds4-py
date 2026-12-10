"""Launch Pax with the packaged ds4 plugin and isolated safe settings."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.settings_store import SettingsStore

from ds4py.agent_composition import think_mode
from ds4py.errors import Ds4pyError
from ds4py.pax_plugin import DS4Settings

if TYPE_CHECKING:
    import argparse


def _home() -> Path:
    configured = os.environ.get("DS4_PAX_HOME")
    if configured is not None and configured != "":
        return Path(configured).expanduser().resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return (cache / "ds4py" / "pax").expanduser().resolve()


def _settings_from_args(args: argparse.Namespace, home: Path) -> DS4Settings:
    return DS4Settings(
        model=args.model,
        ctx=args.ctx,
        tokens=args.tokens,
        backend=args.backend,
        think=think_mode(args),
        seed=args.seed,
        threads=args.threads,
        lib=args.lib,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        tool_profile=args.tool_profile,
        read_only=args.read_only,
        interactive=not args.non_interactive,
        system=args.system,
        store_root=home / "ds4-native",
        request_limit=args.request_limit,
    )


def _validate_options(args: argparse.Namespace) -> None:
    if (args.prompt is not None or args.prompt_file is not None) and not args.non_interactive:
        raise Ds4pyError("--prompt and --prompt-file require --non-interactive with --ui pax")
    for name, option in (("trace", "--trace"), ("prefix_file", "--prefix-file")):
        if getattr(args, name) is not None:
            raise Ds4pyError(f"{option} is not supported with --ui pax")
    if args.trust_project_settings:
        raise Ds4pyError("--trust-project-settings is not supported with --ui pax")
    if args.context_strategy != "compaction":
        raise Ds4pyError("--context-strategy rolling is not supported with --ui pax")


def _configure(home: Path, settings: DS4Settings) -> SettingsStore:
    store = SettingsStore(home / "config" / "pydantic-ai-pax" / "config.db")
    store.save_plugin(
        PluginSettings(
            id="ds4",
            factory="ds4py.pax_plugin:DS4Plugin",
            settings=settings.model_dump(mode="json"),
        )
    )
    # A second naming agent cannot share the one native session. Code mode would
    # replace ds4's native tools with Pax's run_code wrapper.
    store.set("sessions.naming", value=False)
    store.set("run.code_mode", value=False)
    store.set("run.speculative_code_mode", value=False)
    store.set("run.request_limit", settings.request_limit)
    (home / "state").mkdir(parents=True, exist_ok=True)
    return store


def _find_executable() -> str:
    sibling = Path(sys.executable).with_name("pax.exe" if os.name == "nt" else "pax")
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    executable = shutil.which("pax")
    if executable is None:
        raise Ds4pyError("pax executable not found; install ds4py with the agent extra")
    return executable


def run_pax(args: argparse.Namespace) -> int:
    """Configure the isolated Pax home and return the real Pax process status."""
    _validate_options(args)
    executable = _find_executable()
    home = _home()
    settings = _settings_from_args(args, home)
    _configure(home, settings)
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = args.prompt_file.read_bytes().decode("utf-8")
    command = [executable, "--minimal", "-x", "ds4", "-m", "ds4:current"]
    if prompt is not None:
        # Join the value so Pax cannot reparse a dash-leading prompt as its own option.
        command.append(f"--prompt={prompt}")
    env = os.environ.copy()
    env.update(
        {
            "DS4_PAX_HOME": str(home),
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_STATE_HOME": str(home / "state"),
        }
    )
    completed = subprocess.run(command, env=env, check=False)  # noqa: S603 - Fixed argv, never a shell.
    return completed.returncode
