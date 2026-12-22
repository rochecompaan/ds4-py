"""Native tensor-parallel identity construction and leader transport ownership.

The leader owns the transport: it reads the opened engine's identity and gate
schedule, creates the transport, binds it once, and retains it until engine
close. The worker path runs the upstream blocking loop instead of creating a
Python session.
"""

import ctypes as C
from typing import TYPE_CHECKING, Any, Protocol

from ds4py.errors import EngineError

from . import structs

if TYPE_CHECKING:
    from collections.abc import Callable

_GATE_MASK_WORDS = 3

# Every symbol the leader transport path needs; the worker loop additionally
# needs ds4_tp_worker_run.
REQUIRED_LEADER_SYMBOLS = (
    "ds4_tp_create",
    "ds4_tp_free",
    "ds4_tp_send_stop",
    "ds4_engine_tp_bind",
    "ds4_engine_model_bytes",
    "ds4_engine_layer_count",
    "ds4_engine_tp_gate_schedule",
)
REQUIRED_WORKER_SYMBOLS = ("ds4_tp_worker_run",)


class TpLibrary(Protocol):
    """The narrow library surface the TP transport needs."""

    def has(self, name: str) -> bool: ...

    def fn(self, name: str) -> Callable[..., Any]: ...


def tp_available(lib: TpLibrary, role: str) -> bool:
    """True when every symbol the requested role needs is present."""
    required = REQUIRED_LEADER_SYMBOLS if role == "leader" else REQUIRED_WORKER_SYMBOLS
    return all(lib.has(name) for name in required)


def require_tp(lib: TpLibrary, role: str) -> None:
    if not tp_available(lib, role):
        raise EngineError(f"this libds4 does not expose tensor-parallel {role} support")


def build_identity(lib: TpLibrary, raw: int, ctx: int) -> structs.TpIdentity:
    """Read model identity and decode-gate schedule, matching ds4_cli.c's leader."""
    identity = structs.TpIdentity()
    identity.gguf_bytes = lib.fn("ds4_engine_model_bytes")(raw)
    identity.model_id = lib.fn("ds4_engine_model_id")(raw)
    identity.n_layer = lib.fn("ds4_engine_layer_count")(raw)
    identity.n_embd = lib.fn("ds4_engine_embd_dim")(raw)
    identity.n_vocab = lib.fn("ds4_engine_vocab_size")(raw)
    identity.quant_bits = lib.fn("ds4_engine_routed_quant_bits")(raw)
    identity.ctx_size = ctx
    mask = (C.c_uint64 * _GATE_MASK_WORDS)()
    start = C.c_uint32()
    step = C.c_uint32()
    per_token = C.c_uint32()
    lib.fn("ds4_engine_tp_gate_schedule")(raw, C.byref(start), C.byref(step), C.byref(per_token), mask)
    identity.gate_slot_start = start.value
    identity.gate_slot_step = step.value
    identity.gates_per_token = per_token.value
    identity.gate_slot_mask = mask
    return identity


class LeaderTransport:
    """Retained leader transport, freed after the engine is unbound."""

    def __init__(self, lib: TpLibrary, ptr: int) -> None:
        self._lib = lib
        self._ptr = ptr
        self._closed = False

    def send_stop(self) -> None:
        if not self._closed and self._ptr:
            self._lib.fn("ds4_tp_send_stop")(self._ptr)

    def free(self) -> None:
        if not self._closed and self._ptr:
            self._lib.fn("ds4_tp_free")(self._ptr)
            self._closed = True


def create_leader_transport(lib: TpLibrary, raw: int, tp_options: structs.TpOptions, ctx: int) -> LeaderTransport:
    """Create and bind one leader transport; the caller retains it until close."""
    require_tp(lib, "leader")
    identity = build_identity(lib, raw, ctx)
    error = C.create_string_buffer(512)
    out = C.c_void_p()
    if not lib.fn("ds4_tp_create")(C.byref(out), C.byref(tp_options), C.byref(identity), error, len(error)):
        raise EngineError(error.value.decode(errors="replace"))
    ptr = out.value
    if ptr is None:
        raise EngineError("ds4_tp_create returned a null transport")
    transport = LeaderTransport(lib, ptr)
    try:
        bound = lib.fn("ds4_engine_tp_bind")(raw, out, error, len(error))
    except BaseException:
        transport.free()
        raise
    if not bound:
        transport.free()
        raise EngineError(error.value.decode(errors="replace"))
    return transport
