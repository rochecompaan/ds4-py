"""Expose a scripted ds4 agent for ``pax --agent ds4_agent:agent``."""

import asyncio
import atexit
from pathlib import Path

from support import READ_HELLO, build_runtime

runtime = build_runtime(Path.cwd(), READ_HELLO, "Native tool round complete.")
agent = runtime.components.agent


def close_runtime() -> None:
    """Release the event-loop-confined native session at process exit."""
    asyncio.run(runtime.close())


atexit.register(close_runtime)
