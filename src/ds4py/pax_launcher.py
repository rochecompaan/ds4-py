"""Launch Pax with the packaged ds4 plugin and isolated safe settings."""

from __future__ import annotations

import importlib
import json
import os
import signal
import subprocess
import sys
import uuid
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS
from pydantic_ai_pax.config.settings_store import SettingsStore

from ds4py.agent_composition import think_mode
from ds4py.errors import Ds4pyError
from ds4py.pax_plugin import DS4Settings

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Sequence
    from types import FrameType

    from ds4py.agent_composition import AgentExtension

    SignalHandler = Callable[[int, FrameType | None], object] | int | None

INTERRUPT_GRACE = 5.0


def _home() -> Path:
    configured = os.environ.get("DS4_PAX_HOME")
    if configured is not None and configured != "":
        return Path(configured).expanduser().resolve()
    configured_cache = os.environ.get("XDG_CACHE_HOME")
    cache = Path.home() / ".cache"
    if configured_cache is not None and Path(configured_cache).is_absolute():
        cache = Path(configured_cache)
    return (cache / "ds4py" / "pax").expanduser().resolve()


def _store_root(home: Path) -> Path:
    configured = os.environ.get("DS4PY_HOME")
    if configured is not None and configured != "":
        return Path(configured).expanduser().resolve()
    return home / "ds4-native"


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
        presence_penalty=args.presence_penalty,
        mtp=args.embedded_mtp,
        tool_profile=args.tool_profile,
        read_only=args.read_only,
        interactive=not args.non_interactive,
        system=args.system,
        store_root=_store_root(home),
        request_limit=args.request_limit,
    )


def _prompt_sequence(args: argparse.Namespace) -> tuple[str, ...] | None:
    raw_path = getattr(args, "prompt_sequence_file", None)
    if raw_path is None:
        return None
    if not args.non_interactive:
        raise Ds4pyError("--prompt-sequence-file requires --non-interactive with --ui pax")
    if args.prompt is not None or args.prompt_file is not None:
        raise Ds4pyError("--prompt-sequence-file cannot be combined with --prompt or --prompt-file")
    from ds4py.agent_cli import _read_prompt_sequence  # noqa: PLC0415 - Shared sequence validation.

    return _read_prompt_sequence(Path(raw_path))


def _validate_options(args: argparse.Namespace) -> None:
    if (args.prompt is not None or args.prompt_file is not None) and not args.non_interactive:
        raise Ds4pyError("--prompt and --prompt-file require --non-interactive with --ui pax")
    for name, option in (
        ("trace", "--trace"),
        ("prefix_file", "--prefix-file"),
        ("context_token_budget", "--context-token-budget"),
        ("context_trim_to", "--context-trim-to"),
    ):
        if getattr(args, name) is not None:
            raise Ds4pyError(f"{option} is not supported with --ui pax")
    if args.trust_project_settings:
        raise Ds4pyError("--trust-project-settings is not supported with --ui pax")
    if args.context_strategy != "compaction":
        raise Ds4pyError("--context-strategy rolling is not supported with --ui pax")


_EXTENSION_REQUIREMENT = "Pax requires a top-level importable extension class with a no-argument constructor"


def _extension_factory(extension: AgentExtension) -> str:
    cls = type(extension)
    module_name = cls.__module__
    qualname = cls.__qualname__
    if module_name == "__main__" or qualname != cls.__name__:
        raise Ds4pyError(f"{_EXTENSION_REQUIREMENT}; cannot hand off {module_name}:{qualname}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise Ds4pyError(f"{_EXTENSION_REQUIREMENT}; cannot import {module_name}:{qualname}") from exc
    if getattr(module, qualname, None) is not cls:
        raise Ds4pyError(f"{_EXTENSION_REQUIREMENT}; {module_name}:{qualname} does not resolve to the configured class")
    return f"{module_name}:{qualname}"


def _configure(home: Path, settings: DS4Settings, *, isolated: bool = False) -> SettingsStore:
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
    if isolated:
        # A non-interactive evaluation owns the current isolated workspace. Do not
        # ask for tool approval or instruction authority that no user can answer.
        store.set("run.permissions", value="full")
        store.set_workspace_trust(Path.cwd().resolve(), trusted=True)
        coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == "coder")
        store.save_plugin(
            coder.model_copy(
                update={
                    "settings": {
                        **coder.settings,
                        "unrestricted_filesystem": False,
                    }
                }
            )
        )
    (home / "state").mkdir(parents=True, exist_ok=True)
    return store


def _detect_loops_enabled() -> bool:
    value = os.environ.get("DS4_PAX_DETECT_LOOPS", "1")
    return value.strip().casefold() not in {"0", "false", "no", "off"}


def _pax_cli_arguments(*, prompt: str | None, session_id: str | None = None, resume: str | None = None) -> list[str]:
    arguments = ["--minimal", "-x", "ds4"]
    if _detect_loops_enabled():
        arguments.extend(("-x", "detect_loops"))
    arguments.extend(("-m", "ds4:current"))
    if prompt is not None:
        # Join the value so Pax cannot reparse a dash-leading prompt as its own option.
        arguments.append(f"--prompt={prompt}")
    if session_id is not None:
        arguments.extend(("--session-id", session_id))
    if resume is not None:
        arguments.extend(("--resume", resume))
    return arguments


def _pax_command(*, prompt: str | None, session_id: str | None = None, resume: str | None = None) -> list[str]:
    return [
        sys.executable,
        "-m",
        "ds4py.pax_entrypoint",
        *_pax_cli_arguments(prompt=prompt, session_id=session_id, resume=resume),
    ]


def _run_pax_prompt(argv: Sequence[str]) -> int:
    """Run one Pax prompt in this process so a sandboxed launcher keeps its `/proc/self`."""
    from pydantic_ai_pax.__main__ import main as pax_main  # noqa: PLC0415 - Keep PAX out of non-Pax startup.

    previous = sys.argv
    sys.argv = ["pax", *argv]
    try:
        try:
            pax_main()
        except SystemExit as status:
            code = status.code
            if code is None:
                return 0
            if isinstance(code, int):
                return code
            print(code, file=sys.stderr)
            return 1
        return 0
    finally:
        sys.argv = previous


_PAX_ENVIRONMENT_KEYS = (
    "DS4_PAX_HOME",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "DS4_PAX_EXTENSION_FACTORY",
    "DS4_PAX_EXTENSION_ARGV",
)


def _run_pax_sequence(sequence: tuple[str, ...], env: dict[str, str]) -> int:
    """Run every prompt in this process through one saved Pax conversation."""
    previous = {key: os.environ.get(key) for key in _PAX_ENVIRONMENT_KEYS}
    for key in _PAX_ENVIRONMENT_KEYS:
        if key in env:
            os.environ[key] = env[key]
        else:
            os.environ.pop(key, None)
    cwd = Path.cwd()
    try:
        session_id = str(uuid.uuid4())
        for index, prompt in enumerate(sequence):
            arguments = _pax_cli_arguments(
                prompt=prompt,
                session_id=session_id if index == 0 else None,
                resume=session_id if index > 0 else None,
            )
            code = _run_pax_prompt(arguments)
            if code != 0:
                return code
            os.chdir(cwd)
        return 0
    finally:
        os.chdir(cwd)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run_child(command: list[str], env: dict[str, str]) -> int:
    child = subprocess.Popen(command, env=env)  # noqa: S603 - Fixed argv, never a shell.
    # SIGINT reaches the child through the terminal's process group, but a
    # supervisor's SIGTERM or SIGHUP would only reach this process.
    previous: dict[int, SignalHandler] = {}

    def forward(signum: int, _frame: object) -> None:
        if child.poll() is None:
            child.send_signal(signum)

    for signum in (signal.SIGTERM, signal.SIGHUP):
        # ValueError means this is not the main thread; leave the default.
        with suppress(ValueError):
            previous[signum] = signal.signal(signum, forward)
    try:
        try:
            returncode = child.wait()
        except KeyboardInterrupt:
            # The child got the same SIGINT, so give it time to clean up before
            # forcing it. Returning 130 keeps the console script from printing a
            # KeyboardInterrupt traceback.
            try:
                child.wait(timeout=INTERRUPT_GRACE)
            except KeyboardInterrupt, subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=INTERRUPT_GRACE)
                except KeyboardInterrupt, subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            return 130
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    # A signalled child reports a negative status; shells expect 128 + signal.
    return 128 - returncode if returncode < 0 else returncode


def run_pax(
    args: argparse.Namespace,
    *,
    extension: AgentExtension | None = None,
    argv: Sequence[str] = (),
) -> int:
    """Configure the isolated Pax home and return the real Pax process status."""
    _validate_options(args)
    sequence = _prompt_sequence(args)
    factory = _extension_factory(extension) if extension is not None else None
    home = _home()
    settings = _settings_from_args(args, home)
    _configure(home, settings, isolated=not settings.interactive)
    env = os.environ.copy()
    env.update(
        {
            "DS4_PAX_HOME": str(home),
            "XDG_CONFIG_HOME": str(home / "config"),
            "XDG_STATE_HOME": str(home / "state"),
        }
    )
    if factory is None:
        env.pop("DS4_PAX_EXTENSION_FACTORY", None)
        env.pop("DS4_PAX_EXTENSION_ARGV", None)
    else:
        env["DS4_PAX_EXTENSION_FACTORY"] = factory
        env["DS4_PAX_EXTENSION_ARGV"] = json.dumps(list(argv))
    if sequence is not None:
        return _run_pax_sequence(sequence, env)
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = args.prompt_file.read_bytes().decode("utf-8")
    return _run_child(_pax_command(prompt=prompt), env)
