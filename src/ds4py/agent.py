"""Default ds4-py agent composition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, Instrumentation, LocalWorkspace
from pydantic_ai_harness import (
    AskUser,
    RepoContext,
    Shell,
    Skills,
    ToolOutputLimits,
)
from pydantic_ai_harness.ask_user import Answerer as QuestionAnswerer

from ds4py.agent_prompt import DEFAULT_CODING_AGENT_INSTRUCTIONS
from ds4py.agent_prompt_pi import PI_CODING_AGENT_INSTRUCTIONS
from ds4py.capabilities.compaction import LLMCompaction
from ds4py.capabilities.context import ContextStrategy
from ds4py.capabilities.file_system import DS4FileSystem
from ds4py.capabilities.harness_events import HarnessEventBridge
from ds4py.capabilities.pi_profile import PiProfile, resolve_tool_profile
from ds4py.capabilities.run_record import DS4RunRecord
from ds4py.capabilities.shell_jobs import DS4ShellJobs
from ds4py.capabilities.system_notes import DS4SystemNotes
from ds4py.capabilities.tool_errors import ToolErrorRecovery
from ds4py.capabilities.vision import ViewImage
from ds4py.media import has_native_vision

if TYPE_CHECKING:
    from ds4py.agent_composition import ToolProfile
    from ds4py.capabilities.context import ContextComposition
    from ds4py.model import DS4Model


STOCK_ONLY = (DS4FileSystem, Shell, DS4ShellJobs, Skills, ToolOutputLimits, Instrumentation, AskUser)


class AgentOptions(TypedDict, total=False):
    capabilities: list[AbstractCapability]
    instructions: str


@dataclass
class AgentComponents:
    agent: Agent
    components: list[AbstractCapability]
    hosted_components: list[AbstractCapability]
    compactor: LLMCompaction
    instructions: str


def build_agent_components(  # noqa: PLR0913 - Agent composition mirrors the runtime feature set.
    model: DS4Model,
    project_dir: str | Path,
    *,
    read_only: bool = False,
    system: str | None = None,
    interactive: bool = False,
    question_answerer: QuestionAnswerer | None = None,
    session_dir: str | Path | None = None,
    context: ContextComposition | None = None,
    tool_profile: ToolProfile = "auto",
) -> AgentComponents:
    """Build the default capability list and the harness agent."""
    project_dir = Path(project_dir)
    compactor = LLMCompaction(model.binder)
    selected = context.owner if context is not None else None
    if selected is not None and not isinstance(selected, ContextStrategy):
        selected = selected(model.binder, compactor)
    owner = compactor if selected is None else selected
    model.context_owner = owner

    notes = DS4SystemNotes(model.session)
    model.note_provider = notes
    family = getattr(getattr(getattr(model.session, "engine", None), "info", None), "family", "")
    tool_profile = resolve_tool_profile(tool_profile, family=family)

    workspace = LocalWorkspace(project_dir, read_only=read_only)
    components: list[AbstractCapability] = [workspace]
    if tool_profile == "pi":
        profile = PiProfile(project_dir)
        repo_context = RepoContext()
        components.extend([profile, repo_context])
        default_instructions = PI_CODING_AGENT_INSTRUCTIONS
    else:
        repo_context = RepoContext()
        components.extend(
            [
                DS4FileSystem(
                    tools=(
                        "read_file",
                        "write_file",
                        "edit_file",
                        "search_files",
                        "find_files",
                        "create_directory",
                        "file_info",
                    ),
                    root_dir=project_dir,
                    content_hashes=True,
                    read_only=False,
                    max_read_lines=160,
                    max_read_chars=50_000,
                ),
                Shell(),
                DS4ShellJobs(model.session, project_dir),
                repo_context,
                Skills(
                    directories=[
                        project_dir / ".claude" / "skills",
                        project_dir / ".agents" / "skills",
                        Path.home() / ".claude" / "skills",
                    ],
                    missing_directories="skip",
                ),
                ToolOutputLimits(),
            ]
        )
        default_instructions = DEFAULT_CODING_AGENT_INSTRUCTIONS
    recovery = ToolErrorRecovery()
    events = HarnessEventBridge(model.session)
    record = DS4RunRecord(model.session, Path(session_dir or project_dir) / "events.jsonl")
    components.extend([recovery, events, record, Instrumentation(), notes, owner])
    if has_native_vision(getattr(model.session, "engine", None)):
        components.append(ViewImage())
    if interactive and tool_profile != "pi":
        components.append(AskUser(answerer=question_answerer))

    # Pax runs the shared workspace so it defers to ds4's LocalWorkspace and
    # --read-only still holds. It leaves out the stock coder tools (Pax's coder
    # plugin supplies them), AskUser (Pax supplies its own), and Instrumentation
    # (only the stock TUI renders it; --minimal loads no Pax observability plugin
    # to replace it). A new capability reaches Pax unless it is listed here.
    hosted_components = [item for item in components if not isinstance(item, STOCK_ONLY)]
    options: AgentOptions = {
        "capabilities": components,
        "instructions": system if system is not None else default_instructions,
    }
    return AgentComponents(
        agent=Agent(model, **options),
        components=components,
        hosted_components=hosted_components,
        compactor=compactor,
        instructions=options["instructions"],
    )
