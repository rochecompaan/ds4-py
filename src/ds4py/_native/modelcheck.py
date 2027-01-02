"""Isolate ds4's inspection-time exits in a child process."""

import ctypes
import os
import subprocess
import sys
import traceback
from pathlib import Path

from ds4py.errors import EngineError, EngineLockedError, ModelFileError

from .protocol import EngineConfig

NATIVE_LOCKED = 2
NATIVE_REFUSED = 3
PYTHON_ERROR = 4
LEGACY_INSPECT_ARGC = 4


def exit_error(status: int, stderr: str, model: Path, lock_file: Path) -> EngineError | None:
    if status == 0:
        return None
    lines = stderr.splitlines()
    native = [line[5:] for line in lines if line.startswith("ds4: ")]
    if native:
        if status == NATIVE_LOCKED:
            return EngineLockedError(f"{lock_file}: {native[-1]}")
        if status == 1:
            return ModelFileError(f"{model}: {native[-1]}")
        if status == NATIVE_REFUSED:
            return EngineError(native[-1])
    return EngineError(f"model inspection exited with status {status}:\n" + "\n".join(lines[-20:]))


def inspect_model(lib: Path, config: EngineConfig, lock_file: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-P",
            "-m",
            "ds4py._native.modelcheck",
            str(lib),
            str(config.model),
            config.backend,
            str(config.ctx),
            "1" if config.ssd_streaming else "0",
            "" if config.ssd_streaming_cache_bytes is None else str(config.ssd_streaming_cache_bytes),
            str(int(config.mtp)),
        ],
        env={**os.environ, "DS4_LOCK_FILE": str(lock_file)},
        capture_output=True,
        text=True,
        check=False,
    )
    error = exit_error(result.returncode, result.stderr, config.model, lock_file)
    if error is not None:
        raise error


def main(argv: list[str]) -> int:
    try:
        from .api import engine_options  # noqa: PLC0415 - Keep child-only imports out of the parent.
        from .loader import load_library  # noqa: PLC0415 - Keep child-only imports out of the parent.

        if len(argv) == LEGACY_INSPECT_ARGC:
            library_path, model_path, backend, mtp = argv
            context, streaming, budget = "100000", "0", ""
        else:
            library_path, model_path, backend, context, streaming, budget, mtp = argv
        config = EngineConfig(
            Path(model_path),
            ctx=int(context),
            backend=backend,
            ssd_streaming=streaming == "1",
            ssd_streaming_cache_bytes=int(budget) if budget else None,
            mtp=mtp == "1",
        )
        lib = load_library(Path(library_path))
        options = engine_options(config, inspect_only=True, profile=lib.manifest.abi_profile)
        raw = ctypes.c_void_p()
        if lib.fn("ds4_engine_open")(ctypes.byref(raw), ctypes.byref(options)):
            return NATIVE_REFUSED
        lib.fn("ds4_engine_close")(raw)
        return 0  # noqa: TRY300 - Keep close failures inside the child's error boundary.
    except Exception:  # noqa: BLE001 - The child reports every inspection failure to its parent.
        traceback.print_exc()
        return PYTHON_ERROR


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
