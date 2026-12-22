"""Isolate ds4's inspection-time exits in a child process."""

import ctypes
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path

from ds4py.errors import EngineError, EngineLockedError, ModelFileError

from .protocol import EngineConfig, ModelInspection, TpConfig

NATIVE_LOCKED = 2
NATIVE_REFUSED = 3
PYTHON_ERROR = 4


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


def _plain(config: EngineConfig) -> str:
    """Serialize one engine config as validated plain data for the child."""
    return json.dumps(
        {
            "model": str(config.model),
            "ctx": config.ctx,
            "backend": config.backend,
            "threads": config.threads,
            "mtp_path": None if config.mtp_path is None else str(config.mtp_path),
            "mtp_draft_tokens": config.mtp_draft_tokens,
            "mtp": config.mtp,
            "vision_path": None if config.vision_path is None else str(config.vision_path),
            "prefill_chunk": config.prefill_chunk,
            "ssd_streaming": config.ssd_streaming,
            "ssd_streaming_cold": config.ssd_streaming_cold,
            "ssd_cache_experts": config.ssd_cache_experts,
            "ssd_cache_bytes": config.ssd_cache_bytes,
            "ssd_full_layers": config.ssd_full_layers,
            "ssd_preload_experts": config.ssd_preload_experts,
            "tp": None
            if config.tp is None
            else {
                "role": config.tp.role,
                "listen_host": config.tp.listen_host,
                "listen_port": config.tp.listen_port,
                "leader_host": config.tp.leader_host,
                "leader_port": config.tp.leader_port,
                "transport": config.tp.transport,
                "rdma_device": config.tp.rdma_device,
                "rdma_gid_index": config.tp.rdma_gid_index,
                "debug_hash": config.tp.debug_hash,
            },
        }
    )


def _require_int(data: Mapping[str, object], name: str) -> int:
    value = data[name]
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(f"{name} must be an integer")


def _require_int_or_none(data: Mapping[str, object], name: str) -> int | None:
    value = data[name]
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(f"{name} must be an integer or null")


def _require_str(data: Mapping[str, object], name: str) -> str:
    value = data[name]
    if isinstance(value, str):
        return value
    raise TypeError(f"{name} must be a string")


def _require_str_or_none(data: Mapping[str, object], name: str) -> str | None:
    value = data.get(name)
    if value is None:
        return None
    if isinstance(value, str):
        return value
    raise TypeError(f"{name} must be a string or null")


def _require_bool(data: Mapping[str, object], name: str) -> bool:
    value = data[name]
    if isinstance(value, bool):
        return value
    raise TypeError(f"{name} must be a boolean")


def _config_from_plain(raw: str) -> EngineConfig:
    """Reconstruct an EngineConfig from plain data, rejecting wrong types."""
    data = json.loads(raw)
    if not isinstance(data, Mapping):
        raise TypeError("inspection payload must be an object")
    mtp_path = data.get("mtp_path")
    vision_path = data.get("vision_path")
    tp = data.get("tp")
    tp_config: TpConfig | None = None
    if tp is not None:
        if not isinstance(tp, Mapping):
            raise TypeError("tp must be an object or null")
        tp_config = TpConfig(
            role=_require_str(tp, "role"),
            listen_host=_require_str_or_none(tp, "listen_host"),
            listen_port=_require_int(tp, "listen_port"),
            leader_host=_require_str_or_none(tp, "leader_host"),
            leader_port=_require_int(tp, "leader_port"),
            transport=_require_str(tp, "transport"),
            rdma_device=_require_str_or_none(tp, "rdma_device"),
            rdma_gid_index=_require_int_or_none(tp, "rdma_gid_index"),
            debug_hash=_require_int(tp, "debug_hash"),
        )
    return EngineConfig(
        Path(_require_str(data, "model")),
        ctx=_require_int(data, "ctx"),
        backend=_require_str(data, "backend"),
        threads=_require_int(data, "threads"),
        mtp_path=None if mtp_path is None else Path(_require_str(data, "mtp_path")),
        mtp_draft_tokens=_require_int(data, "mtp_draft_tokens"),
        mtp=_require_bool(data, "mtp"),
        vision_path=None if vision_path is None else Path(_require_str(data, "vision_path")),
        prefill_chunk=_require_int(data, "prefill_chunk"),
        ssd_streaming=_require_bool(data, "ssd_streaming"),
        ssd_streaming_cold=_require_bool(data, "ssd_streaming_cold"),
        ssd_cache_experts=_require_int(data, "ssd_cache_experts"),
        ssd_cache_bytes=_require_int(data, "ssd_cache_bytes"),
        ssd_full_layers=_require_int_or_none(data, "ssd_full_layers"),
        ssd_preload_experts=_require_int(data, "ssd_preload_experts"),
        tp=tp_config,
    )


def inspect_model(lib: Path, config: EngineConfig, lock_file: Path) -> ModelInspection:
    result = subprocess.run(
        [
            sys.executable,
            "-P",
            "-m",
            "ds4py._native.modelcheck",
            str(lib),
            _plain(config),
        ],
        env={**os.environ, "DS4_LOCK_FILE": str(lock_file)},
        capture_output=True,
        text=True,
        check=False,
    )
    error = exit_error(result.returncode, result.stderr, config.model, lock_file)
    if error is not None:
        raise error
    try:
        payload = json.loads(result.stdout)
        is_mistral5 = bool(payload["is_mistral5"])
    except (ValueError, KeyError, TypeError) as error:
        raise EngineError(f"model inspection returned an invalid result: {error}") from error
    return ModelInspection(is_mistral5=is_mistral5)


def main(argv: list[str]) -> int:
    try:
        from .api import engine_options  # noqa: PLC0415 - Keep child-only imports out of the parent.
        from .loader import load_library  # noqa: PLC0415 - Keep child-only imports out of the parent.

        lib = load_library(Path(argv[0]))
        config = _config_from_plain(argv[1])
        options = engine_options(
            config,
            inspect_only=True,
            profile=lib.manifest.abi_profile,
        )
        raw = ctypes.c_void_p()
        if lib.fn("ds4_engine_open")(ctypes.byref(raw), ctypes.byref(options)):
            return NATIVE_REFUSED
        try:
            is_mistral5 = bool(lib.fn("ds4_engine_is_mistral5")(raw)) if lib.has("ds4_engine_is_mistral5") else False
        finally:
            lib.fn("ds4_engine_close")(raw)
        print(json.dumps({"is_mistral5": is_mistral5}))
        return 0  # noqa: TRY300 - Keep close failures inside the child's error boundary.
    except Exception:  # noqa: BLE001 - The child reports every inspection failure to its parent.
        traceback.print_exc()
        return PYTHON_ERROR


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
