from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage

_REPO_CONTEXT_ANNOUNCEMENT = (
    "Instruction files (`AGENTS.md`, `CLAUDE.md`) apply to the directory they are in and everything below it. "
    "Where instruction files conflict, the more deeply nested one takes precedence, and the user's direct "
    "instructions take precedence over all of them."
)


def expected_composed_instructions(base: str, project_dir: Path | None = None) -> str:
    """Compose exact ds4 and repository-context text, plus an optional working directory."""
    instructions = f"{base}\n\n{_REPO_CONTEXT_ANNOUNCEMENT}"
    if project_dir is not None:
        instructions += f"\n\nThe working directory is `{project_dir}`."
    return instructions


def run_context(**attributes: Any) -> RunContext[object]:
    """Build a real harness RunContext with only test-specific overrides."""
    context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    return replace(context, **attributes)
