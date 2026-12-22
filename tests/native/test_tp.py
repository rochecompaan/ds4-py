"""Immutable TpConfig validation and engine-option forwarding."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from ds4py._native import structs
from ds4py._native.api import engine_options, validate_engine_config
from ds4py._native.protocol import (
    TP_ROLE_LEADER,
    TP_ROLE_NONE,
    TP_ROLE_WORKER,
    TP_TRANSPORT_RDMA,
    TP_TRANSPORT_TCP,
    EngineConfig,
    TpConfig,
)
from ds4py.errors import EngineError


def test_tp_config_defaults() -> None:
    config = TpConfig(role="leader")
    assert config.listen_host is None
    assert config.listen_port == 0
    assert config.leader_host is None
    assert config.leader_port == 0
    assert config.transport == "tcp"
    assert config.rdma_device is None
    assert config.rdma_gid_index is None
    assert config.debug_hash == 0


def test_tp_config_is_immutable() -> None:
    config = TpConfig(role="leader")
    with pytest.raises(AttributeError):
        config.role = "worker"  # ty: ignore[invalid-assignment]


def test_engine_options_defaults_to_no_tp() -> None:
    options = engine_options(EngineConfig(Path("/m.gguf")), profile="ds4-v2-qwen4")
    assert options.tp.role == TP_ROLE_NONE
    assert options.tp.requested is False
    assert options.tp.listen_host is None
    assert options.tp.leader_host is None


def test_engine_options_forwards_leader_tp(tmp_path: Path) -> None:
    config = EngineConfig(
        Path("/m.gguf"),
        backend="metal",
        tp=TpConfig(role="leader", listen_host="127.0.0.1", listen_port=7000, transport="tcp", debug_hash=4),
    )
    options = engine_options(config, profile="ds4-v2-qwen4")
    tp = options.tp
    assert tp.role == TP_ROLE_LEADER
    assert tp.requested is True
    assert tp.listen_host == b"127.0.0.1"
    assert tp.listen_port == 7000
    assert tp.transport == TP_TRANSPORT_TCP
    assert tp.debug_hash == 4


def test_engine_options_forwards_worker_tp(tmp_path: Path) -> None:
    config = EngineConfig(
        Path("/m.gguf"),
        backend="metal",
        tp=TpConfig(role="worker", leader_host="leader.local", leader_port=7000, transport="rdma", rdma_device="rdma0"),
    )
    tp = engine_options(config, profile="ds4-v2-qwen4").tp
    assert tp.role == TP_ROLE_WORKER
    assert tp.leader_host == b"leader.local"
    assert tp.leader_port == 7000
    assert tp.transport == TP_TRANSPORT_RDMA
    assert tp.rdma_device == b"rdma0"
    assert tp.rdma_gid_index_set is False


@pytest.mark.parametrize(
    ("role", "message"),
    [
        ("coordinator", "role must be"),
        ("", "role must be"),
        ("LEADER", "role must be"),
    ],
)
def test_tp_config_rejects_bad_role(role: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TpConfig(role=role).validate()


def test_tp_config_rejects_bad_transport() -> None:
    with pytest.raises(ValueError, match="transport must be"):
        TpConfig(role="leader", transport="udp").validate()


def test_tp_config_leader_requires_listen_port() -> None:
    with pytest.raises(ValueError, match="listen-port"):
        TpConfig(role="leader").validate()


def test_tp_config_worker_requires_leader_address() -> None:
    with pytest.raises(ValueError, match="leader"):
        TpConfig(role="worker", leader_port=7000).validate()


def test_tp_config_worker_rejects_listen_options() -> None:
    with pytest.raises(ValueError, match="listen"):
        TpConfig(role="worker", leader_host="h", leader_port=7000, listen_port=7001).validate()


def test_tp_config_rdma_options_require_rdma_capable_transport() -> None:
    with pytest.raises(ValueError, match="rdma"):
        TpConfig(role="leader", listen_port=7000, transport="tcp", rdma_device="rdma0").validate()


def test_tp_config_rdma_gid_requires_rdma_device() -> None:
    with pytest.raises(ValueError, match="rdma"):
        TpConfig(role="leader", listen_port=7000, transport="rdma", rdma_gid_index=1).validate()


@pytest.mark.parametrize(
    ("backend", "overrides", "message"),
    [
        ("cpu", {}, "cpu"),
        ("metal", {"ssd_streaming": True}, "ssd"),
        ("metal", {"mtp": True}, "mtp"),
    ],
)
def test_tp_rejects_incompatible_engine_options(backend: str, overrides: dict[str, Any], message: str) -> None:
    config = EngineConfig(
        Path("/m.gguf"),
        backend=backend,
        tp=TpConfig(role="leader", listen_port=7000),
        **overrides,
    )
    with pytest.raises(ValueError, match=message):
        validate_engine_config(config)


class _FakeTpLibrary:
    """Records the TP transport call sequence for lifecycle tests."""

    def __init__(self, *, bind_ok: bool = True, create_ok: bool = True) -> None:
        self.bind_ok = bind_ok
        self.create_ok = create_ok
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self._results = {
            "ds4_engine_model_bytes": 7,
            "ds4_engine_model_id": 10,
            "ds4_engine_layer_count": 6,
            "ds4_engine_embd_dim": 64,
            "ds4_engine_vocab_size": 256,
            "ds4_engine_routed_quant_bits": 8,
        }

    def has(self, name: str) -> bool:
        return name in {
            "ds4_tp_create",
            "ds4_tp_free",
            "ds4_tp_send_stop",
            "ds4_engine_tp_bind",
            "ds4_engine_model_bytes",
            "ds4_engine_layer_count",
            "ds4_engine_tp_gate_schedule",
            "ds4_engine_model_id",
            "ds4_engine_embd_dim",
            "ds4_engine_vocab_size",
            "ds4_engine_routed_quant_bits",
        }

    def fn(self, name: str) -> Callable[..., object]:
        def call(*args: object) -> object:
            self.calls.append((name, args))
            if name == "ds4_tp_create":
                if not self.create_ok:
                    return 0
                args[0]._obj.value = 0x5678  # ty: ignore[unresolved-attribute] - ctypes byref writes through _obj.
                return 1
            if name == "ds4_engine_tp_bind":
                return 1 if self.bind_ok else 0
            return self._results.get(name, 0)

        return call


@pytest.fixture
def fake_tp_lib() -> _FakeTpLibrary:
    return _FakeTpLibrary()


def test_leader_transport_lifecycle_and_free_order(fake_tp_lib: _FakeTpLibrary) -> None:
    from ds4py._native.tp import create_leader_transport

    options = structs.TpOptions(role=TP_ROLE_LEADER, requested=True, listen_port=7000)
    transport = create_leader_transport(fake_tp_lib, 0x1234, options, 4096)
    transport.send_stop()
    transport.free()
    order = [name for name, _ in fake_tp_lib.calls]
    assert order.index("ds4_tp_create") < order.index("ds4_engine_tp_bind")
    assert order.index("ds4_engine_tp_bind") < order.index("ds4_tp_send_stop")
    assert order.index("ds4_tp_send_stop") < order.index("ds4_tp_free")


def test_partial_bind_failure_frees_the_transport(fake_tp_lib: _FakeTpLibrary) -> None:
    from ds4py._native.tp import create_leader_transport

    fake_tp_lib.bind_ok = False
    options = structs.TpOptions(role=TP_ROLE_LEADER, requested=True, listen_port=7000)
    with pytest.raises(EngineError):
        create_leader_transport(fake_tp_lib, 0x1234, options, 4096)
    assert [name for name, _ in fake_tp_lib.calls][-3:] == ["ds4_tp_create", "ds4_engine_tp_bind", "ds4_tp_free"]


def test_require_tp_rejects_missing_symbols() -> None:
    from ds4py._native.tp import require_tp

    class Empty:
        def has(self, name: str) -> bool:
            return False

    with pytest.raises(EngineError, match="does not expose"):
        require_tp(cast("Any", Empty()), "leader")


def test_native_engine_close_orders_tp_cleanup(cc: str, tmp_path: Path, upstream_headers: Path) -> None:
    """Close order: session free -> healthy STOP -> engine close -> transport free."""
    import ctypes
    import subprocess
    from types import SimpleNamespace

    from ds4py._native.api import InstanceLock, NativeEngine
    from ds4py._native.bindings import CORE_BINDINGS, TP_BINDINGS
    from ds4py._native.loader import Library

    path = tmp_path / "tp-stub.so"
    subprocess.run(
        [
            cc,
            "-shared",
            "-fPIC",
            "-I",
            str(upstream_headers),
            str(Path(__file__).with_name("tp_stub.c")),
            "-o",
            str(path),
        ],
        check=True,
    )
    handle = ctypes.CDLL(str(path))
    available = {b.name for b in (*CORE_BINDINGS, *TP_BINDINGS) if hasattr(handle, b.name)}
    bindings = [b for b in (*CORE_BINDINGS, *TP_BINDINGS) if b.name in available]
    lib = Library(
        path,
        cast("Any", None),
        cast("Any", SimpleNamespace(available=available, absent=set())),
        handle,
        bindings,
    )
    lock = InstanceLock.acquire(tmp_path / "tp.lock")
    options = structs.EngineOptions(
        context_size=4096,
        tp=structs.TpOptions(role=TP_ROLE_LEADER, requested=True, listen_port=7000),
    )
    engine = NativeEngine(lib, 0x1234, options, lock)
    engine.bind_tp_transport()
    engine.create_session(64).close()
    engine.close()
    order = [handle.tp_stub_order(i) for i in range(6)]
    session_free = order.index(6)
    send_stop = order.index(3)
    engine_close = order.index(5)
    transport_free = order.index(4)
    assert session_free < send_stop < engine_close < transport_free


def test_tp_worker_entrypoint_requires_leader_address() -> None:
    """The dedicated worker entry parses and validates before any native open."""
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "ds4py.tp_worker"],
        env={**os.environ, "HOME": os.environ.get("HOME", "/tmp")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "tp-leader-host" in result.stderr


def test_tp_worker_entrypoint_reaches_library_load() -> None:
    """With a worker address, the entry reaches the library loader (no silent fallback)."""
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ds4py.tp_worker",
            "--tp-leader-host",
            "leader.local",
            "--tp-leader-port",
            "7000",
            "--lib",
            "/nonexistent/libds4.so",
        ],
        env={**os.environ, "HOME": os.environ.get("HOME", "/tmp")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "library not found" in result.stderr
