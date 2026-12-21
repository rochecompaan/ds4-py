"""Agent command-line parsing and in-process runtime composition."""

import argparse
import asyncio
import sys
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from ds4py import ThinkMode
from ds4py.agent_composition import (
    THINK_MODES,
    AgentExtension,
    DefaultAgentExtension,
    EngineOpenOptions,
    compose_runtime,
    think_mode,
)
from ds4py.errors import Ds4pyError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse

    from ds4py.runtime import AgentRuntime
    from ds4py.tui_commands import SlashCommandRegistry


_MAX_THINK_LEVEL = 100


def _level(value: str) -> int:
    level = int(value)
    if not 1 <= level <= _MAX_THINK_LEVEL:
        raise argparse.ArgumentTypeError("think level must be between 1 and 100")
    return level


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def _add_memory_options(parser: argparse.ArgumentParser) -> None:
    """Add the shared prefill/SSD/vision engine options to a parser."""
    parser.add_argument("--vision", dest="vision_path", type=Path)
    parser.add_argument("--prefill-chunk", type=int, default=0)
    parser.add_argument("--ssd-streaming", action="store_true")
    parser.add_argument("--ssd-streaming-cold", action="store_true")
    parser.add_argument("--ssd-streaming-cache-experts", dest="ssd_cache_experts", type=int, default=0)
    parser.add_argument("--ssd-streaming-cache-bytes", dest="ssd_cache_bytes", type=int, default=0)
    parser.add_argument("--ssd-streaming-full-layers", dest="ssd_full_layers", type=int)
    parser.add_argument("--ssd-streaming-preload-experts", dest="ssd_preload_experts", type=int, default=0)


def parser(extension: AgentExtension | None = None) -> argparse.ArgumentParser:
    extension = DefaultAgentExtension() if extension is None else extension
    result = argparse.ArgumentParser(prog=extension.program)
    result.add_argument("--ui", choices=("stock", "pax"), default="stock")
    result.add_argument("--non-interactive", action="store_true")
    prompts = result.add_mutually_exclusive_group()
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file", type=Path)
    result.add_argument("--system")
    result.add_argument("--prefix-file", type=Path)
    result.add_argument("--trace", type=Path)
    result.add_argument("--read-only", action="store_true")
    result.add_argument("--tool-profile", choices=("auto", "native", "pi"), default="auto")
    result.add_argument("-m", "--model", default="ds4flash.gguf")
    result.add_argument("-c", "--ctx", type=int, default=100_000)
    result.add_argument("-n", "--tokens", type=int, default=50_000)
    result.add_argument("--request-limit", type=_positive_int, default=100)
    result.add_argument("--context-strategy", choices=("compaction", "rolling"), default="compaction")
    result.add_argument("--context-token-budget", type=_positive_int)
    result.add_argument("--context-trim-to", type=_positive_int)
    result.add_argument("--trust-project-settings", action="store_true")
    result.add_argument("--temp", type=float)
    result.add_argument("--top-k", type=int)
    result.add_argument("--top-p", type=float)
    result.add_argument("--min-p", type=float)
    result.add_argument("--presence-penalty", type=float)
    result.add_argument("--embedded-mtp", action="store_true")
    result.add_argument("--seed", type=int)
    _add_memory_options(result)
    think = result.add_mutually_exclusive_group()
    think.add_argument("--think", nargs="?", const="high", choices=tuple(THINK_MODES))
    think.add_argument("--think-level", type=_level)
    think.add_argument("--think-max", dest="think_mode", action="store_const", const=ThinkMode.MAX)
    think.add_argument("--nothink", dest="think_mode", action="store_const", const=ThinkMode.NONE)
    backends = result.add_mutually_exclusive_group()
    backends.add_argument("--backend")
    for backend in ("cpu", "metal", "cuda"):
        backends.add_argument(f"--{backend}", dest="backend", action="store_const", const=backend)
    result.add_argument("-t", "--threads", type=int, default=0)
    result.add_argument("--lib", type=Path)
    extension.configure_parser(result)
    return result


async def _question_answerer(request: AskUserRequest) -> AskUserResponse:
    """Read AskUser choices and return its typed response."""
    from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserResponse

    from ds4py.question_answers import selected_labels

    answers = []
    for question in request.questions:
        print(question.question, file=sys.stderr, flush=True)
        for index, option in enumerate(question.options, 1):
            description = f" — {option.description}" if bool(option.description) else ""
            print(f"  {index}. {option.label}{description}", file=sys.stderr, flush=True)
        answer = sys.stdin.readline()
        if answer == "":
            return AskUserResponse(cancelled=True)
        selected = selected_labels(question, answer)
        if selected is None:
            return AskUserResponse(cancelled=True)
        answers.append(AskUserAnswer(header=question.header, selected=selected))
    return AskUserResponse(answers=tuple(answers))


@contextmanager
def open_runtime(
    args: argparse.Namespace,
    project_dir: str | Path,
    *,
    read_only: bool = False,
    extension: AgentExtension | None = None,
    extension_config: object = None,
) -> Generator[AgentRuntime]:
    """Open the canonical agent stack with its CLI interaction services."""
    from ds4py.capabilities.context import ContextComposition

    hooks_configured = extension is not None
    extension = DefaultAgentExtension() if extension is None else extension
    project_dir = Path(project_dir)
    rolling_settings = None
    if args.context_strategy == "rolling":
        from ds4py.context_paging.settings import resolve_settings
        from ds4py.store import SessionStore

        rolling_settings = resolve_settings(
            project_dir=project_dir,
            store_root=SessionStore().root,
            project_trusted=args.trust_project_settings,
            token_budget=args.context_token_budget,
            trim_to=args.context_trim_to,
        )
    options = EngineOpenOptions(
        model=args.model,
        ctx=args.ctx if rolling_settings is None else min(args.ctx, rolling_settings.token_budget),
        backend=args.backend,
        think=think_mode(args),
        seed=args.seed,
        threads=args.threads,
        lib=args.lib,
        tokens=args.tokens,
        interactive=not args.non_interactive,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        mtp=args.embedded_mtp,
        tool_profile=args.tool_profile,
        vision_path=args.vision_path,
        prefill_chunk=args.prefill_chunk,
        ssd_streaming=args.ssd_streaming,
        ssd_streaming_cold=args.ssd_streaming_cold,
        ssd_cache_experts=args.ssd_cache_experts,
        ssd_cache_bytes=args.ssd_cache_bytes,
        ssd_full_layers=args.ssd_full_layers,
        ssd_preload_experts=args.ssd_preload_experts,
    )
    runtime, close = compose_runtime(
        options,
        project_dir,
        read_only=read_only,
        system=args.system,
        question_answerer=_question_answerer if options.interactive else None,
        request_limit=args.request_limit,
        context=(
            None
            if rolling_settings is None
            else ContextComposition.rolling(
                enabled=rolling_settings.enabled,
                token_budget=rolling_settings.token_budget,
                trim_to=rolling_settings.trim_to if rolling_settings.trim_to_explicit else None,
            )
        ),
        project_trusted=args.trust_project_settings,
        extension=extension,
        extension_config=extension_config,
        before_identity_change=extension.before_identity_change if hooks_configured else None,
        after_identity_change=extension.after_identity_change if hooks_configured else None,
    )
    try:
        try:
            yield runtime
        finally:
            asyncio.run(runtime.close())
    finally:
        close()


def command(
    args: argparse.Namespace,
    *,
    extension: AgentExtension | None = None,
    extension_config: object = None,
    project_dir: Path | None = None,
) -> int:
    from ds4py.engine.prefix import load_prefix
    from ds4py.noninteractive import run_noninteractive
    from ds4py.prefill_trace import PrefillTraceWriter

    extension_configured = extension is not None
    extension = DefaultAgentExtension() if extension is None else extension
    project_dir = Path.cwd() if project_dir is None else project_dir
    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = args.prompt_file.read_bytes().decode("utf-8")
    with open_runtime(
        args,
        project_dir,
        read_only=args.read_only,
        extension=extension if extension_configured else None,
        extension_config=extension_config,
    ) as runtime:
        if args.prefix_file is not None:
            runtime.load_prefix(load_prefix(args.prefix_file))
        trace = (
            PrefillTraceWriter(
                runtime.model.session,
                args.trace,
                think=runtime.model.session.engine.think,
            )
            if args.trace is not None
            else nullcontext()
        )
        with trace:
            if args.non_interactive:
                return asyncio.run(run_noninteractive(runtime, prompt, program=extension.program))
            configure_commands = extension.configure_commands if extension_configured else None
            return asyncio.run(_run_tui(runtime, prompt, configure_commands=configure_commands))


async def _run_tui(
    runtime: AgentRuntime,
    prompt: str | None,
    *,
    configure_commands: Callable[[SlashCommandRegistry, AgentRuntime], None] | None = None,
) -> int:
    from ds4py.tui import TUI

    tui = TUI(runtime, configure_commands=configure_commands)
    from pydantic_ai_harness import AskUser

    components = getattr(getattr(runtime, "components", None), "components", ())
    questions = next(
        (item for item in components if isinstance(item, AskUser)),
        None,
    )
    if questions is not None:
        questions.answerer = tui.ask
    if prompt is not None:
        return await tui.run(prompt)
    return await tui.run()


def _run_pax(args: argparse.Namespace, *, extension: AgentExtension | None, argv: Sequence[str]) -> int:
    # Check before the import: pax_launcher imports the optional package itself,
    # so importing it first would raise ModuleNotFoundError instead of Ds4pyError.
    if find_spec("pydantic_ai_pax") is None:
        raise Ds4pyError("pydantic-ai-pax not found; install ds4py with the agent extra")
    from ds4py.pax_launcher import run_pax

    return run_pax(args, extension=extension, argv=argv)


def main(argv: list[str], *, extension: AgentExtension | None = None) -> int:
    active_extension = DefaultAgentExtension() if extension is None else extension
    arg_parser = parser(active_extension)
    args = arg_parser.parse_args(argv)
    if args.non_interactive and args.prompt is None and args.prompt_file is None:
        arg_parser.error("--non-interactive requires --prompt or --prompt-file")
    project_dir = Path.cwd()
    try:
        if args.ui == "pax":
            return _run_pax(args, extension=extension, argv=argv)
        extension_config = active_extension.resolve_extension_config(args, project_dir)
        return command(
            args,
            extension=extension,
            extension_config=extension_config,
            project_dir=project_dir,
        )
    except (Ds4pyError, OSError, UnicodeError, ValueError) as exc:
        print(f"{active_extension.program}: {exc}", file=sys.stderr)
        return 1
