"""TP leader signal-handler ownership and interrupt-window tests."""

import signal
import threading
import time
from typing import Any

import pytest

from ds4py.engine import worker


@pytest.fixture(autouse=True)
def reset_interrupt_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker, "_interrupt_count", 0)
    monkeypatch.setattr(worker, "_interrupt_original", None)


def test_interrupt_handler_refcount_and_restore() -> None:
    original = signal.getsignal(worker._TP_INTERRUPT_SIGNAL)
    assert worker._install_interrupt_handler() is True
    assert worker._install_interrupt_handler() is True
    assert worker._interrupt_count == 2
    worker._restore_interrupt_handler()
    assert worker._interrupt_count == 1
    worker._restore_interrupt_handler()
    assert worker._interrupt_count == 0
    assert signal.getsignal(worker._TP_INTERRUPT_SIGNAL) is original


def test_interrupt_handler_skips_on_non_main_thread() -> None:
    result: dict[str, bool] = {}

    def run() -> None:
        result["installed"] = worker._install_interrupt_handler()

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert result["installed"] is False
    assert worker._interrupt_count == 0


def test_interrupt_native_call_only_signals_while_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    signalled: list[Any] = []
    monkeypatch.setattr(worker.signal, "pthread_kill", lambda ident, signum: signalled.append(ident))
    monkeypatch.setattr(worker, "_TP_INTERRUPT_GRACE", 0.2)

    def block() -> None:
        time.sleep(0.3)

    # Not binding: no signal is sent and the loop returns without waiting out
    # the full grace.
    thread = threading.Thread(target=block)
    thread.start()
    start = time.monotonic()
    worker._interrupt_native_call(thread, threading.Event())  # binding not set
    elapsed = time.monotonic() - start
    thread.join()
    assert signalled == []
    assert elapsed < 0.3, "must not spin the full grace while the thread is not binding"


def test_interrupt_native_call_signals_while_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    signalled: list[Any] = []
    monkeypatch.setattr(worker.signal, "pthread_kill", lambda ident, signum: signalled.append(ident))
    monkeypatch.setattr(worker, "_TP_INTERRUPT_GRACE", 0.2)
    binding = threading.Event()
    binding.set()

    def block() -> None:
        time.sleep(0.1)

    thread = threading.Thread(target=block)
    thread.start()
    worker._interrupt_native_call(thread, binding)
    thread.join()
    assert signalled != []
