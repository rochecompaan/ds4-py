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
from ds4py.errors import EngineError

if TYPE_CHECKING:
    import argparse

SignalHandler = Callable[[int, FrameType | None], object] | int | None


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
    return _supervised_worker(native, config)


def _supervised_worker(native: LibNative, config: EngineConfig) -> int:
    """Fork the worker open+loop into a child and supervise it from here.

    The parent keeps the signal handlers. On SIGINT/SIGTERM it terminates and
    reaps the child (the native loop cannot unwind), then exits; the leader is
    the survivor and runs its own close path on the worker's EOF.
    """
    pid = os.fork()
    if pid == 0:
        # Child: the real worker. os._exit skips interpreter teardown; the
        # native loop owns the engine, and the leader owns the survivor close.
        os._exit(_run_worker_child(native, config))
    return _supervise_child(pid)


def _run_worker_child(native: LibNative, config: EngineConfig) -> int:
    engine = native.open_engine(config)
    try:
        return engine.run_tp_worker()
    finally:
        engine.close()


def _supervise_child(pid: int) -> int:
    """Wait for the worker child, terminating it on SIGINT/SIGTERM and reaping it."""
    previous: dict[int, SignalHandler] = {}

    def terminate(signum: int, frame: object) -> None:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)

    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(ValueError):  # Not the main thread; leave the default disposition.
            previous[sig] = signal.signal(sig, terminate)

    try:
        while True:
            try:
                waited, status = os.waitpid(pid, 0)
            except InterruptedError:
                continue  # A delivered signal interrupted waitpid; keep waiting.
            except ChildProcessError:
                return 1  # Already reaped elsewhere.
            if waited == pid:
                break
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    return 1


if __name__ == "__main__":
    from ds4py.cli import main

    sys.exit(main(["tp-worker", *sys.argv[1:]]))
