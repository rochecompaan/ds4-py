"""Shared prefill, SSD-streaming, and vision engine CLI options.

Raw, stock agent, and Pax all expose the same engine memory options. Keeping the
argument definitions here prevents the three parser surfaces from drifting.
This module deliberately imports only argparse and pathlib so the lightweight
core CLI can use it without pulling in the agent or Pax stack.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse


def add_memory_options(parser: argparse.ArgumentParser) -> None:
    """Add the shared prefill/SSD/vision engine options to a parser."""
    parser.add_argument("--vision", dest="vision_path", type=Path)
    parser.add_argument("--prefill-chunk", type=int, default=0)
    parser.add_argument("--ssd-streaming", action="store_true")
    parser.add_argument("--ssd-streaming-cold", action="store_true")
    parser.add_argument("--ssd-streaming-cache-experts", dest="ssd_cache_experts", type=int, default=0)
    parser.add_argument("--ssd-streaming-cache-bytes", dest="ssd_cache_bytes", type=int, default=0)
    parser.add_argument("--ssd-streaming-full-layers", dest="ssd_full_layers", type=int)
    parser.add_argument("--ssd-streaming-preload-experts", dest="ssd_preload_experts", type=int, default=0)
