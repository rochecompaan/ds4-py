"""Dedicated tensor-parallel worker entry point (``ds4py tp-worker``).

Runs the same model/options as the leader but executes upstream's blocking
worker loop instead of creating a normal Python session. The upstream worker
loop blocks on a control-socket read that loops on ``EINTR``, so it cannot
unwind on SIGINT; this command therefore runs the open+loop in a supervised
child process and handles SIGINT/SIGTERM in the parent, terminating and reaping
the child so no native process is abandoned. The leader observes the worker's
EOF and runs its own close path.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING

from ds4py._native.api import LibNative
from ds4py._native.loader import load_library
from ds4py._native.protocol import EngineConfig
from ds4py.cli_tp import resolve_tp_config
from ds4py.errors import Ds4pyError, EngineError

if TYPE_CHECKING:
    import argparse
    from multiprocessing.process import BaseProcess

SignalHandler = Callable[[int, FrameType | None], object] | int | None


def command(args: argparse.Namespace) -> int:
    tp_config = resolve_tp_config(args)
    if tp_config is None or tp_config.role != "worker":
        raise EngineError("ds4py tp-worker requires the worker role (--tp-role worker)")
    library = load_library(args.lib)
    native = LibNative(library)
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
    return _supervised_worker(library.path, config)


def _supervised_worker(lib: Path, config: EngineConfig) -> int:
    """Run the worker open+loop in a fresh process and supervise it from here.

    The child must be a new process, not a fork: macOS gives a forked child no
    Metal compiler service, so the engine cannot open there. The parent keeps
    the signal handlers. On SIGINT/SIGTERM it terminates and reaps the child
    (the native loop cannot unwind), then exits; the leader is the survivor and
    runs its own close path on the worker's EOF.
    """
    child = multiprocessing.get_context("spawn").Process(target=_run_worker_child, args=(lib, config))
    child.start()
    return _supervise_child(child)


def _run_worker_child(lib: Path, config: EngineConfig) -> None:
    # os._exit skips interpreter teardown; the native loop owns the engine, and
    # the leader owns the survivor close.
    os._exit(_run_worker(lib, config))


def _run_worker(lib: Path, config: EngineConfig) -> int:
    try:
        engine = LibNative(load_library(lib)).open_engine(config)
        try:
            return engine.run_tp_worker()
        finally:
            engine.close()
    except (Ds4pyError, OSError) as exc:
        print(f"ds4py: {exc}", file=sys.stderr, flush=True)
        return 1


def _supervise_child(child: BaseProcess) -> int:
    """Wait for the worker child, terminating it on SIGINT/SIGTERM and reaping it."""
    previous: dict[int, SignalHandler] = {}

    def terminate(signum: int, frame: object) -> None:
        child.terminate()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(ValueError):  # Not the main thread; leave the default disposition.
            previous[sig] = signal.signal(sig, terminate)

    try:
        child.join()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    code = child.exitcode
    if code is None:
        return 1  # Already reaped elsewhere.
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    from ds4py.cli import main

    sys.exit(main(["tp-worker", *sys.argv[1:]]))
