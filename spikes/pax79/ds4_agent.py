"""Expose a scripted ds4 agent for ``pax --agent ds4_agent:agent``."""

import asyncio
import atexit
from pathlib import Path

from support import READ_HELLO, build_runtime

runtime, close_engine = build_runtime(Path.cwd(), READ_HELLO, "Native tool round complete.")
agent = runtime.components.agent


def close_runtime() -> None:
    """Release the event-loop-confined native session and engine at process exit."""
    try:
        asyncio.run(runtime.close())
    finally:
        close_engine()


atexit.register(close_runtime)
