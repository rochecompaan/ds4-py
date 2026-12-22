"""Thread-confined ctypes lifecycle and ownership adapters for ds4."""

import ctypes as C
import fcntl
import os
import threading
import weakref
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol, Self, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from ds4py.engine.sampling import SamplingPolicy

    from .loader import Library

from ds4py.abi.shaders import metal_source_env
from ds4py.errors import EmptyPromptError, EngineError, EngineLockedError, VisionUnsupported

from . import chat, payload, structs, tp, vision
from ._results import bool_result, int_result
from .modelcheck import inspect_model
from .protocol import (
    BACKENDS,
    TP_ROLE_LEADER,
    TP_ROLE_WORKER,
    TP_TRANSPORT_AUTO,
    TP_TRANSPORT_RDMA,
    TP_TRANSPORT_TCP,
    CancelFn,
    EngineConfig,
    EngineInfo,
    LibraryIdentity,
    ProgressFn,
    SamplingOptionsInput,
    Snapshot,
    SyncStatus,
    TpConfig,
    VisionEmbedding,
    family_of,
)

_open_lock = threading.Lock()

_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1


def _require_uint(value: int, name: str, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0 or value > maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}")


class _PayloadLibrary(Protocol):
    def has(self, name: str) -> bool: ...

    def fn(self, name: str) -> Callable[..., Any]: ...


def file_payloads_supported(library: _PayloadLibrary, session: int) -> bool:
    """Return native support, treating a freshly probed absent symbol as legacy support."""
    if not library.has("ds4_session_supports_payload"):
        return True
    return bool_result(library.fn("ds4_session_supports_payload")(session))


# Instance locking and open-time configuration.
def lock_path() -> Path:
    return Path(os.environ.get("DS4_LOCK_FILE") or "/tmp/ds4.lock")  # noqa: S108 - Preserve the documented default lock location.


def engine_lock_path() -> Path:
    path = lock_path()
    return path.with_name(path.name + ".engine")


class InstanceLock:
    def __init__(self, fd: int) -> None:
        self._fd = fd

    @classmethod
    def acquire(cls, path: Path) -> InstanceLock:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pid = os.read(fd, 64).decode(errors="replace").strip()
                owner = f" (pid {pid})" if pid else ""
                raise EngineLockedError(
                    f"another ds4 process holds {path}{owner}; stop it or set DS4_LOCK_FILE"
                ) from None
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
        except BaseException:
            os.close(fd)
            raise
        return cls(fd)

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@contextmanager
def _open_environment(second: Path, sources: dict[str, str]) -> Generator[None]:
    changes = {key: value for key, value in sources.items() if key not in os.environ}
    changes["DS4_LOCK_FILE"] = str(second)
    previous = {key: os.environ.get(key) for key in changes}
    try:
        os.environ.update(changes)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def validate_engine_config(config: EngineConfig) -> None:
    """Reject invalid option values and dependencies before any native open.

    This is the single validation path shared by the parent engine open and the
    isolated model-inspection child, so both always see the same rules.
    """
    _require_uint(config.prefill_chunk, "prefill_chunk", _UINT32_MAX)
    _require_uint(config.ssd_cache_experts, "ssd_cache_experts", _UINT32_MAX)
    _require_uint(config.ssd_cache_bytes, "ssd_cache_bytes", _UINT64_MAX)
    _require_uint(config.ssd_preload_experts, "ssd_preload_experts", _UINT32_MAX)
    if config.ssd_full_layers is not None:
        _require_uint(config.ssd_full_layers, "ssd_full_layers", _UINT32_MAX)
    # Expert-cache and full-layer controls only mean something with SSD streaming.
    if not config.ssd_streaming:
        for present, name in (
            (config.ssd_streaming_cold, "ssd_streaming_cold"),
            (config.ssd_cache_experts != 0, "ssd_cache_experts"),
            (config.ssd_cache_bytes != 0, "ssd_cache_bytes"),
            (config.ssd_full_layers is not None, "ssd_full_layers"),
            (config.ssd_preload_experts != 0, "ssd_preload_experts"),
        ):
            if present:
                raise ValueError(f"--{name} requires --ssd-streaming")
    # Routed-expert SSD streaming is Metal/CUDA/ROCm only.
    if config.ssd_streaming and config.backend == "cpu":
        raise ValueError("--ssd-streaming requires --metal, --cuda, or --rocm")
    # Tensor parallelism shares no native path with SSD streaming, embedded
    # MTP drafting, or the CPU backend; fail before any parent open.
    if config.tp is not None:
        config.tp.validate()
        if config.backend in ("cpu", "rocm"):
            raise ValueError(f"tensor parallelism requires --metal or --cuda (not {config.backend})")
        if config.ssd_streaming:
            raise ValueError("tensor parallelism cannot run with --ssd-streaming")
        if config.mtp:
            raise ValueError("tensor parallelism cannot run with --embedded-mtp")


def _tp_options(tp: TpConfig) -> structs.TpOptions:
    role = TP_ROLE_LEADER if tp.role == "leader" else TP_ROLE_WORKER
    transport = {"auto": TP_TRANSPORT_AUTO, "rdma": TP_TRANSPORT_RDMA, "tcp": TP_TRANSPORT_TCP}[tp.transport]
    return structs.TpOptions(
        role=role,
        requested=True,
        listen_host=tp.listen_host.encode() if tp.listen_host is not None else None,
        listen_port=tp.listen_port,
        leader_host=tp.leader_host.encode() if tp.leader_host is not None else None,
        leader_port=tp.leader_port,
        transport=transport,
        rdma_device=tp.rdma_device.encode() if tp.rdma_device is not None else None,
        rdma_gid_index=tp.rdma_gid_index if tp.rdma_gid_index is not None else 0,
        rdma_gid_index_set=tp.rdma_gid_index is not None,
        debug_hash=tp.debug_hash,
    )


def engine_options(
    config: EngineConfig, *, inspect_only: bool = False, profile: str
) -> structs.EngineOptions | structs.LegacyEngineOptions:
    validate_engine_config(config)
    if config.backend not in BACKENDS:
        raise ValueError(f"unknown backend: {config.backend}")
    if profile not in structs.PROFILE_STRUCTS:
        raise ValueError(f"unknown ABI profile: {profile}")
    cls = structs.PROFILE_STRUCTS[profile]["ds4_engine_options"]
    full_layers = config.ssd_full_layers
    return cast(
        "structs.EngineOptions | structs.LegacyEngineOptions",
        cls(
            model_path=os.fsencode(config.model),
            backend=BACKENDS[config.backend],
            n_threads=config.threads,
            context_size=config.ctx,
            placement_ctx_hint=config.ctx,
            mtp_path=os.fsencode(config.mtp_path) if config.mtp_path is not None else None,
            mtp_draft_tokens=config.mtp_draft_tokens,
            glm_mtp=config.mtp,
            mtp_margin=3.0,
            vision_path=os.fsencode(config.vision_path) if config.vision_path is not None else None,
            prefill_chunk=config.prefill_chunk,
            ssd_streaming=config.ssd_streaming,
            ssd_streaming_cold=config.ssd_streaming_cold,
            ssd_streaming_cache_experts=config.ssd_cache_experts,
            ssd_streaming_cache_bytes=config.ssd_cache_bytes,
            ssd_streaming_full_layers=0 if full_layers is None else full_layers,
            ssd_streaming_full_layers_set=full_layers is not None,
            ssd_streaming_preload_experts=config.ssd_preload_experts,
            tp=_tp_options(config.tp) if config.tp is not None else structs.TpOptions(),
            inspect_only=inspect_only,
        ),
    )


class LibNative:
    def __init__(self, lib: Library) -> None:
        self.lib = lib
        self.backend = lib.manifest.backend
        self.library_identity = LibraryIdentity(lib.manifest.source_commit, lib.manifest.library_sha256)
        self.restore_enabled = lib.manifest.live_checks.get("restore", {}).get("ok") is not False

    def bind(self, name: str) -> Callable[..., Any]:
        return self.lib.fn(name)

    def parse_think_level(self, text: str) -> int | None:
        mode = C.c_int()
        return mode.value if self.bind("ds4_think_mode_parse_level")(text.encode(), C.byref(mode)) else None

    def think_mode_for_context(self, mode: int, ctx: int) -> int:
        return int_result(self.bind("ds4_think_mode_for_context")(mode, ctx))

    def open_engine(self, config: EngineConfig) -> NativeEngine:
        """Inspect then open, holding the original lock until engine close.

        Inspection is diagnostic, not protection against every native exit:
        it skips tokenizer loading. Invalid tokenizer tables, missing required
        tokens, model changes between inspection and open, and GPU setup errors
        can terminate Python. Keep the model unchanged for the engine lifetime.
        Open temporarily changes process-wide lock and Metal source variables.
        The open lock serializes ds4py opens, not other threads or subprocesses.
        Do not start
        ds4 subprocesses during open: another thread's child can inherit that
        path, take the second lock first, and make native open exit(2). These
        restrictions reduce risk but do not guarantee against process termination.
        """
        validate_engine_config(config)  # Reject invalid options before the inspection child or native open.
        with _open_lock:
            lock = InstanceLock.acquire(lock_path())
            try:
                second = engine_lock_path()
                sources = (
                    metal_source_env(
                        self.lib.path.resolve().parent,
                        self.lib.manifest.metal_sources,
                        os.environ,
                    )
                    if self.backend == "metal"
                    else {}
                )
                inspection = inspect_model(self.lib.path, config, second)
                if inspection.is_mistral5 and config.mtp_path is not None:
                    raise EngineError(  # noqa: TRY301 - Reject before parent open, inside the guarded lock scope.
                        "Mistral 5 has an embedded predictor, not an external mtp_path drafter"
                    )
                options = engine_options(config, profile=self.lib.manifest.abi_profile)
                raw = C.c_void_p()
                with _open_environment(second, sources):
                    status = self.bind("ds4_engine_open")(C.byref(raw), C.byref(options))
                if status:
                    raise EngineError(  # noqa: TRY301 - Keep native open cleanup in the same guarded scope.
                        f"ds4_engine_open failed ({status})"
                    )
                try:
                    return NativeEngine(self.lib, cast("int", raw.value), options, lock)
                except BaseException:
                    self.bind("ds4_engine_close")(raw)
                    raise
            except BaseException:
                lock.close()
                raise


# Engine and session calls share thread and closed-handle checks.
class _Handle:
    def __init__(self, lib: Library, raw: int) -> None:
        self._lib, self.raw = lib, raw
        self._thread = threading.get_ident()

    def _assert_thread(self) -> None:
        if threading.get_ident() != self._thread:
            raise AssertionError("native handle used on another thread")

    def _call(self, name: str, *args: Any) -> Any:
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        return self._lib.fn(name)(self.raw, *args)


class NativeEngine(_Handle):
    def __init__(
        self,
        lib: Library,
        raw: int,
        options: structs.EngineOptions | structs.LegacyEngineOptions,
        lock: InstanceLock,
    ) -> None:
        super().__init__(lib, raw)
        self._options, self._lock = options, lock
        self._model_path = options.model_path
        self._sessions: weakref.WeakSet[NativeSession] = weakref.WeakSet()
        # Retain cleanup ownership even if a wrapper is collected off-thread.
        self._session_allocations: set[int] = set()
        self._tp: tp.LeaderTransport | None = None
        self._info = self._read_info()

    def info(self) -> EngineInfo:
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        return self._info

    def _read_info(self) -> EngineInfo:
        def get(name: str) -> Any:
            return self._call("ds4_engine_" + name)

        deep, glm, qwen = get("is_deepseek41"), get("is_glm_dsa"), get("is_qwen4")
        mellum = get("is_mellum") if self._lib.has("ds4_engine_is_mellum") else False
        mistral5 = get("is_mistral5") if self._lib.has("ds4_engine_is_mistral5") else False
        mistral5_model_id = (
            get("mistral5_model_id").decode() if mistral5 and self._lib.has("ds4_engine_mistral5_model_id") else None
        )
        has_sampling_defaults = self._lib.has("ds4_apply_qwen4_sampling_defaults")
        return EngineInfo(
            get("model_name").decode(),
            get("model_id"),
            family_of(deepseek41=deep, glm=glm, qwen=qwen, mellum=mellum, mistral5=mistral5),
            deep,
            glm,
            qwen,
            get("has_vision"),
            get("routed_quant_bits"),
            get("mtp_draft_tokens"),
            get("vocab_size"),
            mellum,
            is_qwen4_35b=get("is_qwen4_35b") if self._lib.has("ds4_engine_is_qwen4_35b") else False,
            is_mistral5=mistral5,
            mistral5_model_id=mistral5_model_id,
            mtp_exact_sampling=(get("mtp_exact_sampling") if self._lib.has("ds4_engine_mtp_exact_sampling") else False),
            has_speculative=self._lib.has("ds4_session_eval_speculative"),
            has_native_sampling_defaults=has_sampling_defaults,
            has_qwen4_sampling_defaults=has_sampling_defaults,
        )

    def tokenize(self, text: str, *, rendered: bool = False) -> list[int]:
        self._assert_thread()
        tokens = structs.Tokens()
        try:
            self._call(
                "ds4_tokenize_rendered_chat" if rendered else "ds4_tokenize_text",
                text.encode(),
                C.byref(tokens),
            )
            return list(tokens.v[: tokens.len])
        finally:
            self._lib.fn("ds4_tokens_free")(C.byref(tokens))

    def chat_begin(self) -> list[int]:
        """Return the chat-begin delta on the owning worker thread."""
        return chat.append_delta(self, (), "ds4_chat_begin")

    def think_prefix(self, prefix: Sequence[int], mode: int) -> list[int]:
        """Return only the appended think delta; worker-thread use only."""
        return chat.append_delta(self, prefix, "ds4_chat_append_think_prefix", mode)

    def render_message(self, prefix: Sequence[int], role: str, content: str) -> list[int]:
        """Return the native role/message delta without changing prefix; worker only."""
        return chat.append_delta(
            self,
            prefix,
            "ds4_chat_append_message",
            role.encode(),
            content.encode(),
        )

    def assistant_prefix(self, prefix: Sequence[int], mode: int) -> list[int]:
        """Return only the appended assistant opener; worker-thread use only."""
        return chat.append_delta(self, prefix, "ds4_chat_append_assistant_prefix", mode)

    def qwen_reasoning_effort(self, mode: int) -> str | None:
        """Copy borrowed effort text to Python, or return None; worker only."""
        return chat.qwen_reasoning_effort(self, mode)

    def apply_native_sampling_defaults(self, mode: int, options: SamplingOptionsInput) -> SamplingOptionsInput:
        native = structs.SamplingOptions(**asdict(options))
        self._call("ds4_apply_qwen4_sampling_defaults", mode, C.byref(native))
        return replace(
            options,
            temperature=native.temperature,
            top_p=native.top_p,
            min_p=native.min_p,
            top_k=native.top_k,
            presence_penalty=native.presence_penalty,
        )

    def apply_qwen4_sampling_defaults(self, mode: int, options: SamplingOptionsInput) -> SamplingOptionsInput:
        """Compatibility alias for the shared Qwen4/Mistral sampling helper."""
        return self.apply_native_sampling_defaults(mode, options)

    def token_text(self, token: int) -> bytes:
        length = C.c_size_t()
        ptr = self._call("ds4_token_text", token, C.byref(length))
        try:
            return C.string_at(ptr, length.value)
        finally:
            self._lib.free(ptr)

    def encode_vision(self, data: bytes | Path) -> vision.NativeVisionEmbedding:
        """Encode PNG/JPEG bytes or a file path into an owning embedding."""
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        if isinstance(data, bytes):
            return vision.encode_memory(self, data)
        return vision.encode_file(self, os.fsdecode(data))

    def render_multimodal(
        self,
        prefix: Sequence[int],
        role: str,
        text_parts: Sequence[str],
        data: Sequence[bytes],
    ) -> tuple[list[int], tuple[vision.VisionSpan, ...]]:
        """Compute a pure multimodal render, freeing transient embeddings.

        Encodes each image, computes the token delta and immutable span
        snapshots, and frees the transient embeddings. The session's vision pool
        and span set are not touched; commit registers separately.
        """
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        embeddings: list[vision.NativeVisionEmbedding] = []
        try:
            for item in data:
                embeddings.append(self.encode_vision(item))
            return vision.render_multimodal_delta(self, prefix, role, text_parts, embeddings)
        except BaseException:
            for embedding in embeddings:
                embedding.close()
            raise

    def has_vision_encoder(self) -> bool:
        """True only when every symbol a vision session needs is present."""
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        return self._info.has_vision and all(self._lib.has(name) for name in vision.REQUIRED_VISION_SYMBOLS)

    def eos(self) -> int:
        return int_result(self._call("ds4_token_eos"))

    def is_stop(self, token: int) -> bool:
        return bool_result(self._call("ds4_token_is_stop", token))

    def is_stop_for_think_mode(self, token: int, mode: int) -> bool:
        """Apply the native mode-aware stop policy on the owning worker."""
        return bool_result(self._call("ds4_token_is_stop_for_think_mode", token, mode))

    def create_session(self, ctx: int) -> NativeSession:
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        raw = C.c_void_p()
        if self._lib.fn("ds4_session_create")(C.byref(raw), self.raw, ctx):
            raise EngineError("ds4_session_create failed")
        self._session_allocations.add(cast("int", raw.value))
        session = NativeSession(self, cast("int", raw.value))
        self._sessions.add(session)
        return session

    def bind_tp_transport(self) -> None:
        """Leader: create and bind the transport after open, before sessions.

        The worker role runs the upstream blocking loop instead and never calls
        this method. A non-leader engine is a no-op.
        """
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        if self._options.tp.role != TP_ROLE_LEADER:
            return
        if self._tp is not None:
            raise EngineError("tensor-parallel transport is already bound")
        self._tp = tp.create_leader_transport(self._lib, self.raw, self._options.tp, self._options.context_size)

    def run_tp_worker(self) -> int:
        """Worker: run the upstream blocking worker loop until STOP or error."""
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        tp.require_tp(self._lib, "worker")
        return int(self._lib.fn("ds4_tp_worker_run")(self.raw, C.byref(self._options.tp)))

    def close(self) -> None:
        self._assert_thread()
        if self.raw:
            for session in list(self._sessions):
                session.close()
            while self._session_allocations:
                raw = self._session_allocations.pop()
                self._lib.fn("ds4_session_free")(raw)
            # Close order: stop session work, healthy STOP, engine close/unbind,
            # then free the transport.
            if self._tp is not None:
                self._tp.send_stop()
            self._lib.fn("ds4_engine_close")(self.raw)
            if self._tp is not None:
                self._tp.free()
            self.raw = 0
            self._lock.close()


class NativeSnapshot:
    def __init__(self, lib: Library, data: structs.SessionSnapshot) -> None:
        self._lib, self._data = lib, data
        self.nbytes = data.len
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._lib.fn("ds4_session_snapshot_free")(C.byref(self._data))
            self._closed = True


class NativeStagedPayload:
    def __init__(self, lib: Library, data: structs.SessionPayloadFile) -> None:
        self._lib, self._data = lib, data
        self.bytes = data.bytes
        self._closed = False

    def write(self, file: BinaryIO) -> None:
        if self._closed:
            raise EngineError("staged payload is closed")
        error = C.create_string_buffer(512)
        with payload.native_stream(file, "wb") as stream:
            status = self._lib.fn("ds4_session_write_staged_payload")(C.byref(self._data), stream, error, len(error))
        if status:
            raise EngineError(error.value.decode(errors="replace"))

    def close(self) -> None:
        if not self._closed:
            self._lib.fn("ds4_session_payload_file_free")(C.byref(self._data))
            self._closed = True


def _tokens(tokens: Sequence[int]) -> structs.Tokens:
    array = (C.c_int * len(tokens))(*tokens)
    return structs.Tokens(array, len(tokens), len(tokens))


class NativeSession(_Handle):
    def __init__(self, engine: NativeEngine, raw: int) -> None:
        super().__init__(engine._lib, raw)
        self._engine = engine
        self._progress = self._cancel = self._callback_error = None
        self._progress_fn = structs.PROGRESS_FN(self._on_progress)
        self._cancel_fn = structs.CANCEL_FN(self._on_cancel)
        self._vision_pool: list[structs.VisionSpan] = []
        self._vision_spans: list[structs.VisionSpan] = []

    def _on_progress(self, ud: Any, event: bytes, current: int, total: int) -> None:
        try:
            if self._progress is not None and self._callback_error is None:
                self._progress(event.decode(), current, total)
        except BaseException as exc:  # noqa: BLE001 - Propagate every callback failure to the worker.
            self._callback_error = exc

    def _on_cancel(self, ud: Any) -> bool:
        if self._callback_error is not None:
            return True
        try:
            return bool(self._cancel and self._cancel())
        except BaseException as exc:  # noqa: BLE001 - Cancellation must stop native work on every failure.
            self._callback_error = exc
            return True

    def _error_call(self, name: str, *args: Any) -> None:
        error = C.create_string_buffer(512)
        status = self._call(name, *args, error, len(error))
        if status:
            raise EngineError(error.value.decode(errors="replace"))

    def sync(
        self,
        tokens: Sequence[int],
        *,
        progress: ProgressFn | None = None,
        cancel: CancelFn | None = None,
    ) -> SyncStatus:
        self._assert_thread()
        self._progress, self._cancel, self._callback_error = progress, cancel, None
        try:
            self._call("ds4_session_set_progress", self._progress_fn, None)
            self._call("ds4_session_set_display_progress", self._progress_fn, None)
            self._call("ds4_session_set_cancel", self._cancel_fn, None)
            if not tokens:
                raise EmptyPromptError("empty prompt")
            error = C.create_string_buffer(512)
            status = self._call("ds4_session_sync", C.byref(_tokens(tokens)), error, len(error))
            if self._callback_error is not None:
                raise self._callback_error
            if status == 0:
                return SyncStatus.DONE
            if status == SyncStatus.INTERRUPTED.value:
                return SyncStatus.INTERRUPTED
            raise EngineError(error.value.decode(errors="replace"))
        finally:
            self._call("ds4_session_set_progress", structs.PROGRESS_FN(), None)
            self._call("ds4_session_set_display_progress", structs.PROGRESS_FN(), None)
            self._call("ds4_session_set_cancel", structs.CANCEL_FN(), None)
            self._progress = self._cancel = self._callback_error = None

    def sync_multimodal(
        self,
        tokens: Sequence[int],
        *,
        progress: ProgressFn | None = None,
        cancel: CancelFn | None = None,
    ) -> SyncStatus:
        """Synchronize a multimodal prompt using this session's retained spans."""
        self._assert_thread()
        if not self._lib.has("ds4_session_sync_multimodal"):
            raise VisionUnsupported("this native library does not expose multimodal sync")
        self._progress, self._cancel, self._callback_error = progress, cancel, None
        spans = (structs.VisionSpan * len(self._vision_spans))(*self._vision_spans) if self._vision_spans else None
        try:
            self._call("ds4_session_set_progress", self._progress_fn, None)
            self._call("ds4_session_set_display_progress", self._progress_fn, None)
            self._call("ds4_session_set_cancel", self._cancel_fn, None)
            if not tokens:
                raise EmptyPromptError("empty prompt")
            error = C.create_string_buffer(512)
            status = self._call(
                "ds4_session_sync_multimodal",
                C.byref(_tokens(tokens)),
                spans,
                len(self._vision_spans),
                error,
                len(error),
            )
            if self._callback_error is not None:
                raise self._callback_error
            if status == 0:
                return SyncStatus.DONE
            if status == SyncStatus.INTERRUPTED.value:
                return SyncStatus.INTERRUPTED
            raise EngineError(error.value.decode(errors="replace"))
        finally:
            self._call("ds4_session_set_progress", structs.PROGRESS_FN(), None)
            self._call("ds4_session_set_display_progress", structs.PROGRESS_FN(), None)
            self._call("ds4_session_set_cancel", structs.CANCEL_FN(), None)
            self._progress = self._cancel = self._callback_error = None

    def append_multimodal(
        self,
        role: str,
        text_parts: Sequence[str],
        embeddings: Sequence[VisionEmbedding],
        prefix: Sequence[int],
    ) -> tuple[list[int], tuple[vision.VisionSpan, ...]]:
        """Append one multimodal message, retaining transferred spans on success."""
        self._assert_thread()
        native_embeddings = [cast("vision.NativeVisionEmbedding", embedding) for embedding in embeddings]
        delta, spans = vision.append_multimodal_delta(self._engine, prefix, role, text_parts, native_embeddings)
        self._vision_pool.extend(spans)
        self._vision_spans.extend(spans)
        return delta, tuple(vision.snapshot(span) for span in spans)

    def register_vision(self, embeddings: Sequence[VisionEmbedding]) -> None:
        """Register already-encoded embeddings into the retained pool.

        Unlike :meth:`append_multimodal`, this computes no token layout: the
        span positions are filled later by :meth:`set_vision_spans`. Each
        embedding's ownership transfers into a pool span on success; on failure
        the caller keeps ownership and closes them.
        """
        self._assert_thread()
        spans: list[structs.VisionSpan] = []
        for embedding in embeddings:
            native = cast("vision.NativeVisionEmbedding", embedding)
            span = structs.VisionSpan()
            span.token_start = 0
            span.embedding = native.transfer()
            spans.append(span)
        self._vision_pool.extend(spans)

    def set_vision_spans(self, spans: Sequence[vision.VisionSpan]) -> None:
        """Rebuild the active span order from snapshots, reusing retained data.

        Retained embedding data stays in the pool until close/reset, so a failed
        replacement can still roll back to an earlier span set without a leak.
        """
        self._assert_thread()
        used = [False] * len(self._vision_pool)
        rebuilt: list[structs.VisionSpan] = []
        for snapshot_span in spans:
            match: int | None = None
            for index, native_span in enumerate(self._vision_pool):
                if not used[index] and bytes(native_span.embedding.fingerprint) == snapshot_span.fingerprint:
                    match = index
                    break
            if match is None:
                raise EngineError("vision span has no retained embedding data to rebuild")
            used[match] = True
            native = structs.VisionSpan()
            native.token_start = snapshot_span.token_start
            native.embedding = self._vision_pool[match].embedding
            rebuilt.append(native)
        self._vision_spans = rebuilt

    def prune_vision_pool(self) -> None:
        """Free pool embeddings no longer referenced by the active span set.

        Call only after a successful commit, once rollback is impossible; the
        pool keeps dropped data through ``set_vision_spans`` so a failed
        replacement can still restore the original span set.
        """
        self._assert_thread()

        def address(span: structs.VisionSpan) -> int | None:
            return C.cast(span.embedding.data, C.c_void_p).value

        active = {address(span) for span in self._vision_spans}
        kept: list[structs.VisionSpan] = []
        freed: list[structs.VisionSpan] = []
        for span in self._vision_pool:
            (kept if address(span) in active else freed).append(span)
        self._vision_pool = kept
        for span in freed:
            self._lib.fn("ds4_vision_embedding_free")(C.byref(span.embedding))

    def clear_vision_spans(self) -> None:
        """Free every retained embedding exactly once."""
        self._assert_thread()
        for span in self._vision_pool:
            self._lib.fn("ds4_vision_embedding_free")(C.byref(span.embedding))
        self._vision_pool.clear()
        self._vision_spans.clear()

    def has_vision_state(self) -> bool:
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        return vision.has_vision_state(self)

    def sample(
        self,
        temperature: float,
        top_k: int,
        top_p: float,
        min_p: float,
        rng: C.c_uint64,
    ) -> int:
        return int_result(self._call("ds4_session_sample", temperature, top_k, top_p, min_p, C.byref(rng)))

    def argmax(self) -> int:
        return int_result(self._call("ds4_session_argmax"))

    def copy_logits(self, out: Any) -> None:
        """Copy into a vocabulary-sized writable float32 buffer; worker only."""
        from .logits import copy_logits  # noqa: PLC0415 - Keep native module initialization acyclic.

        copy_logits(self, out)

    def set_logits(self, values: Sequence[float]) -> None:
        """Replace logits from a vocabulary-sized sequence; worker only."""
        from .logits import set_logits  # noqa: PLC0415 - Keep native module initialization acyclic.

        set_logits(self, values)

    def eval(self, token: int) -> None:
        self._error_call("ds4_session_eval", token)

    def eval_speculative(
        self,
        first_token: int,
        max_tokens: int,
        eos_token: int,
        sampling: SamplingPolicy,
        rng: C.c_uint64,
    ) -> list[int]:
        accepted = (C.c_int * 17)()
        error = C.create_string_buffer(512)
        status = self._call(
            "ds4_session_eval_speculative",
            first_token,
            max_tokens,
            eos_token,
            sampling.temperature,
            sampling.top_k,
            sampling.top_p,
            sampling.min_p,
            C.byref(rng),
            accepted,
            17,
            error,
            len(error),
        )
        if status < 0:
            raise EngineError(error.value.decode(errors="replace"))
        return list(accepted[:status])

    def presence_penalty_supported(self) -> bool:
        return self._lib.has("ds4_session_begin_sampling") and self._lib.has("ds4_session_note_output")

    def begin_sampling(self, presence_penalty: float) -> None:
        if not self._lib.has("ds4_session_begin_sampling"):
            if presence_penalty:
                raise EngineError("presence penalty is not supported by this legacy libds4")
            return
        self._call("ds4_session_begin_sampling", presence_penalty)

    def note_output(self, token: int) -> None:
        if self._lib.has("ds4_session_note_output"):
            self._call("ds4_session_note_output", token)

    def rewind(self, pos: int) -> None:
        self._call("ds4_session_rewind", pos)

    def pos(self) -> int:
        return int_result(self._call("ds4_session_pos"))

    def ctx(self) -> int:
        return int_result(self._call("ds4_session_ctx"))

    def tokens(self) -> list[int]:
        data = self._call("ds4_session_tokens").contents
        return list(data.v[: data.len])

    def common_prefix(self, tokens: Sequence[int]) -> int:
        return int_result(self._call("ds4_session_common_prefix", C.byref(_tokens(tokens))))

    def checkpoint_valid(self) -> bool:
        return bool_result(self._call("ds4_session_checkpoint_valid"))

    def invalidate(self) -> None:
        self._call("ds4_session_invalidate")

    def file_payloads_supported(self) -> bool:
        self._assert_thread()
        if not self.raw:
            raise EngineError("native handle is closed")
        return file_payloads_supported(self._lib, self.raw)

    def payload_bytes(self) -> int:
        return int_result(self._call("ds4_session_payload_bytes"))

    def stage_payload(self) -> NativeStagedPayload:
        self._assert_thread()
        data = structs.SessionPayloadFile()
        try:
            self._error_call("ds4_session_stage_payload", C.byref(data))
            return NativeStagedPayload(self._lib, data)
        except BaseException:
            self._lib.fn("ds4_session_payload_file_free")(C.byref(data))
            raise

    def load_payload(self, file: BinaryIO, payload_bytes: int) -> None:
        self._assert_thread()
        with payload.native_stream(file, "rb") as stream:
            self._error_call("ds4_session_load_payload", stream, payload_bytes)

    def save_snapshot(self) -> NativeSnapshot:
        self._assert_thread()
        data = structs.SessionSnapshot()
        try:
            self._error_call("ds4_session_save_snapshot", C.byref(data))
            return NativeSnapshot(self._lib, data)
        except BaseException:
            self._lib.fn("ds4_session_snapshot_free")(C.byref(data))
            raise

    def load_snapshot(self, snap: Snapshot) -> None:
        self._assert_thread()
        native_snap = cast("NativeSnapshot", snap)
        if native_snap._closed:
            raise EngineError("snapshot is closed")
        self._error_call("ds4_session_load_snapshot", C.byref(native_snap._data))

    def close(self) -> None:
        self._assert_thread()
        if self.raw:
            raw, self.raw = self.raw, 0
            self._engine._sessions.discard(self)
            # A weakref callback may have closed the engine before __del__.
            # The registry, not a stale wrapper pointer, owns the right to free.
            if raw in self._engine._session_allocations:
                self._engine._session_allocations.remove(raw)
                self.clear_vision_spans()
                self._lib.fn("ds4_session_free")(raw)

    def __del__(self) -> None:
        # Cyclic GC may run on any thread. Leave off-thread allocations to the
        # engine's owner-thread close; never call C or assert from that finalizer.
        if self.raw and threading.get_ident() == self._thread:
            self.close()
