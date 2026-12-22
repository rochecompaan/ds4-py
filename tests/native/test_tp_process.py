"""Process-level tensor-parallel signal, peer-failure, and mismatch tests.

These drive the real ``python -m ds4py`` / ``python -m ds4py.tp_worker`` entry
points against a compiled TP stub, so they exercise the actual signal, shutdown,
and peer-failure path without needing a real Metal model. Blocking native calls
are made deterministic via environment variables.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from typing import Any


@pytest.fixture
def tp_stub_lib(cc: str, tmp_path: Path, upstream_headers: Path) -> Path:
    """Compile the TP stub and publish a manifest so load_library can use it."""
    from ds4py._native.bindings import CORE_BINDINGS, TP_BINDINGS
    from ds4py._native.loader import LIB_NAME
    from ds4py._native.typemap import TYPE_MAP_VERSION
    from ds4py.abi import probe as probe_mod
    from ds4py.abi.manifest import (
        BindingRecord,
        Manifest,
        file_sha256,
        manifest_path,
        profile_binding_required,
    )

    lib = tmp_path / LIB_NAME
    subprocess.run(
        [
            cc,
            "-shared",
            "-fPIC",
            "-I",
            str(upstream_headers),
            str(Path(__file__).with_name("tp_full_stub.c")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    signatures = probe_mod.probe_signatures(upstream_headers, CORE_BINDINGS, cc, tmp_path / "sig")
    abi_profile, layouts = probe_mod.probe_abi(upstream_headers, cc, tmp_path / "layouts")
    headers = probe_mod.header_hashes(upstream_headers)
    tp_hashes = probe_mod.tp_header_hashes(upstream_headers)
    tp_layout = probe_mod.probe_tp_layout(upstream_headers, cc, tmp_path / "tp-layout") if tp_hashes else None
    tp_signatures = probe_mod.probe_tp_signatures(upstream_headers, TP_BINDINGS, cc, tmp_path / "tp-sig")
    import ctypes

    handle = ctypes.CDLL(str(lib))

    def ok(b: Any) -> bool:
        return signatures[b.name].ok and hasattr(handle, b.name)

    manifest = Manifest(
        TYPE_MAP_VERSION,
        abi_profile,
        LIB_NAME,
        file_sha256(lib),
        str(upstream_headers),
        None,
        "cuda",  # Non-metal backend: validate() skips metal shaders; TP is allowed on cuda.
        headers,
        probe_mod.headers_known(headers),
        {
            b.name: BindingRecord(
                b.normalized,
                b.required or profile_binding_required(abi_profile, b.name),
                b.source,
                ok(b),
                "" if ok(b) else signatures[b.name].message,
            )
            for b in CORE_BINDINGS
        },
        layouts,
        tp_headers=tp_hashes,
        tp_layouts={"ds4_tp_identity": tp_layout} if tp_layout is not None else {},
        tp_bindings={
            b.name: BindingRecord(
                b.normalized,
                False,
                b.source,
                tp_signatures[b.name].ok and hasattr(handle, b.name),
                tp_signatures[b.name].message,
            )
            for b in TP_BINDINGS
        },
    )
    manifest.write(manifest_path(lib))
    return lib


def _env(tmp_path: Path, name: str, **extra: str) -> dict[str, str]:
    env = {**os.environ, "DS4_LOCK_FILE": str(tmp_path / f"{name}.lock"), "HOME": os.environ.get("HOME", "/tmp")}
    env.update(extra)
    return env


def _assert_lock_released(path: Path) -> None:
    from ds4py._native.api import InstanceLock

    lock = InstanceLock.acquire(path)
    lock.close()


def test_leader_startup_failure_is_bounded(tp_stub_lib: Path, tmp_path: Path) -> None:
    """A leader whose worker never connects must unwind cleanly on SIGINT."""
    lock = tmp_path / "leader-fail.lock"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ds4py",
            "raw",
            "hi",
            "-m",
            "m.gguf",
            "--cuda",
            "-c",
            "64",
            "-n",
            "5",
            "--lib",
            str(tp_stub_lib),
            "--tp-role",
            "leader",
            "--tp-listen-port",
            "17031",
        ],
        env=_env(tmp_path, "leader-fail", DS4_TP_STUB_BLOCK_CREATE="1"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(2.0)
    proc.send_signal(signal.SIGINT)
    try:
        _out, err = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        pytest.fail("leader hung after SIGINT during worker-startup failure")
    assert "DS4_TP_STUB_CREATE_BLOCKED" in err, "leader must reach the blocking accept before SIGINT"
    assert "DS4_TP_STUB_ENGINE_CLOSED" in err, "leader must run its engine close on interrupt"
    assert proc.returncode != 0
    _assert_lock_released(lock)


def test_worker_sigint_terminates_and_reaps(tp_stub_lib: Path, tmp_path: Path) -> None:
    """SIGINT while ds4_tp_worker_run blocks must reap the supervised worker."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ds4py.tp_worker",
            "-m",
            "m.gguf",
            "--cuda",
            "-c",
            "64",
            "--lib",
            str(tp_stub_lib),
            "--tp-leader-host",
            "127.0.0.1",
            "--tp-leader-port",
            "17032",
        ],
        env=_env(tmp_path, "worker-sigint"),  # no stop file -> loop blocks forever
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(2.0)
    proc.send_signal(signal.SIGINT)
    try:
        _out, _err = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        pytest.fail("worker hung after SIGINT while blocked in ds4_tp_worker_run")
    assert proc.returncode != 0, "worker must terminate on SIGINT, not return success"


def test_worker_clean_stop_exits_zero(tp_stub_lib: Path, tmp_path: Path) -> None:
    """A worker that receives STOP returns 0 and the process exits cleanly."""
    stop = tmp_path / "stop"
    stop.write_text("")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ds4py.tp_worker",
            "-m",
            "m.gguf",
            "--cuda",
            "-c",
            "64",
            "--lib",
            str(tp_stub_lib),
            "--tp-leader-host",
            "127.0.0.1",
            "--tp-leader-port",
            "17033",
        ],
        env=_env(tmp_path, "worker-stop", DS4_TP_STUB_STOP=str(stop)),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_peer_kill_leader_death_worker_survives(tp_stub_lib: Path, tmp_path: Path) -> None:
    """Killing a connected leader makes the worker observe EOF and exit."""
    port = "17034"
    lock = tmp_path / "peer-worker.lock"
    worker = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ds4py.tp_worker",
            "-m",
            "m.gguf",
            "--cuda",
            "-c",
            "64",
            "--lib",
            str(tp_stub_lib),
            "--tp-leader-host",
            "127.0.0.1",
            "--tp-leader-port",
            port,
        ],
        env=_env(tmp_path, "peer-worker", DS4_TP_STUB_PORT=port),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    leader = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ds4py",
            "raw",
            "hi",
            "-m",
            "m.gguf",
            "--cuda",
            "-c",
            "64",
            "-n",
            "5",
            "--lib",
            str(tp_stub_lib),
            "--tp-role",
            "leader",
            "--tp-listen-port",
            port,
        ],
        env=_env(tmp_path, "peer-leader", DS4_TP_STUB_PORT=port, DS4_TP_STUB_BLOCK_BIND="1"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(2.0)  # let both connect; the leader is idle in bind, the worker is in its read loop
    leader.kill()
    leader.communicate(timeout=10)
    try:
        _wout, werr = worker.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.communicate()
        pytest.fail("worker did not observe the leader's EOF and exit")
    assert "DS4_TP_STUB_ENGINE_CLOSED" in werr, "worker must run its engine close after peer EOF"
    assert worker.returncode == 1, "worker reports peer failure (nonzero), not a clean STOP"
    _assert_lock_released(lock)


def test_identity_mismatch_fails_before_bind(tp_stub_lib: Path, tmp_path: Path) -> None:
    """A mismatched identity must fail ds4_tp_create and clean up, never bind."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ds4py",
            "raw",
            "hi",
            "-m",
            "m.gguf",
            "--cuda",
            "-c",
            "64",
            "-n",
            "5",
            "--lib",
            str(tp_stub_lib),
            "--tp-role",
            "leader",
            "--tp-listen-port",
            "17035",
        ],
        env=_env(tmp_path, "mismatch", DS4_TP_STUB_MISMATCH="1"),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1
    assert "identity mismatch" in result.stderr
    assert "DS4_TP_STUB_ENGINE_CLOSED" in result.stderr
