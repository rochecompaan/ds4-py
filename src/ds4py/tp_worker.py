"""Dedicated tensor-parallel worker entry point (``ds4py tp-worker``).

Runs the same model/options as the leader but executes upstream's blocking
worker loop instead of creating a normal Python session. No Python sampling or
transcript is created; the engine closes when the loop returns.
"""

from __future__ import annotations

import signal
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from ds4py._native.api import LibNative
from ds4py._native.loader import load_library
from ds4py._native.protocol import EngineConfig
from ds4py.cli_tp import resolve_tp_config
from ds4py.errors import EngineError

if TYPE_CHECKING:
    import argparse


def command(args: argparse.Namespace) -> int:
    tp_config = resolve_tp_config(args)
    if tp_config is None or tp_config.role != "worker":
        raise EngineError("ds4py tp-worker requires the worker role (--tp-role worker)")
    native = LibNative(load_library(args.lib))
    backend = args.backend
    if backend is not None and backend != native.backend:
        raise EngineError(
            f"this libds4 was built for {native.backend}, not {backend}; run ds4py build --backend {backend}"
        )
    config = EngineConfig(
        Path(args.model),
        ctx=args.ctx,
        backend=native.backend,
        threads=args.threads,
        vision_path=args.vision_path,
        prefill_chunk=args.prefill_chunk,
        ssd_streaming=args.ssd_streaming,
        ssd_streaming_cold=args.ssd_streaming_cold,
        ssd_cache_experts=args.ssd_cache_experts,
        ssd_cache_bytes=args.ssd_cache_bytes,
        ssd_full_layers=args.ssd_full_layers,
        ssd_preload_experts=args.ssd_preload_experts,
        tp=tp_config,
    )
    engine = native.open_engine(config)
    try:
        # The worker loop blocks in a native control-socket read that loops on
        # EINTR, so the default deferred KeyboardInterrupt never fires while
        # ds4_tp_worker_run is running. Restore the OS default so Ctrl+C
        # terminates the worker immediately; the leader detects the closed
        # socket and shuts down, so neither rank is abandoned.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        return engine.run_tp_worker()
    finally:
        engine.close()


if __name__ == "__main__":
    from ds4py.cli import main

    sys.exit(main(["tp-worker", *sys.argv[1:]]))
