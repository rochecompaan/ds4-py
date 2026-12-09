"""Settings for the packaged Pax frontend."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ds4py import ThinkMode
from ds4py.agent_composition import ToolProfile


class DS4Settings(BaseModel):
    """Native engine and runtime settings supplied by the ds4py launcher."""

    model_config = ConfigDict(extra="forbid")

    model: str = "ds4flash.gguf"
    ctx: int = 100_000
    tokens: int = 50_000
    backend: str | None = None
    think: int = int(ThinkMode.HIGH)
    seed: int | None = None
    threads: int = 0
    lib: Path | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    tool_profile: ToolProfile = "auto"
    read_only: bool = False
    trust_project: bool = False
    system: str | None = None
    store_root: Path
    request_limit: int = 100
