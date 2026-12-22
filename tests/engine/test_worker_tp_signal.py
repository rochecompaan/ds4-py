"""TP leader signal-handler ownership and interrupt-window tests."""

import signal
import threading
import time
from concurrent.futures import Future
from typing import Any

import pytest

from ds4py.engine import worker


@pytest.fixture(autouse=True)
def reset_interrupt_state(monkeypatch: pytest.MonkeyPatch) -> Any:
    original = signal.getsignal(worker._TP_INTERRUPT_SIGNAL)
    monkeypatch.setattr(worker, "_interrupt_count", 0)
    monkeypatch.setattr(worker, "_interrupt_original", None)
    yield
    # Restore the original disposition and drop any leaked refcount.
    monkeypatch.setattr(worker, "_interrupt_count", 0)
    monkeypatch.setattr(worker, "_interrupt_original", None)
    signal.signal(worker._TP_INTERRUPT_SIGNAL, original)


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


def test_background_install_is_ignored_alongside_main() -> None:
    """A background install never increments or restores the refcount (R2-1)."""
    original = signal.getsignal(worker._TP_INTERRUPT_SIGNAL)
    assert worker._install_interrupt_handler() is True  # main thread owns it
    assert worker._interrupt_count == 1

    result: dict[str, bool] = {}

    def run() -> None:
        result["installed"] = worker._install_interrupt_handler()

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert result["installed"] is False
    assert worker._interrupt_count == 1, "background install must not increment the refcount"
    # The main-thread owner still holds the handler; restore it exactly once.
    worker._restore_interrupt_handler()
    assert worker._interrupt_count == 0
    assert signal.getsignal(worker._TP_INTERRUPT_SIGNAL) is original


def test_interrupt_native_call_signals_while_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    signalled: list[Any] = []
    monkeypatch.setattr(worker.signal, "pthread_kill", lambda ident, signum: signalled.append(ident))
    monkeypatch.setattr(worker, "_TP_INTERRUPT_GRACE", 0.2)
    binding = threading.Event()
    binding.set()
    ready = Future()  # pending: still in the bind window

    def block() -> None:
        time.sleep(0.1)

    thread = threading.Thread(target=block)
    thread.start()
    worker._interrupt_native_call(thread, binding, ready)
    thread.join()
    assert signalled != []


def test_interrupt_native_call_stops_when_ready_already_done(monkeypatch: pytest.MonkeyPatch) -> None:
    signalled: list[Any] = []
    monkeypatch.setattr(worker.signal, "pthread_kill", lambda ident, signum: signalled.append(ident))
    monkeypatch.setattr(worker, "_TP_INTERRUPT_GRACE", 30.0)  # long grace; must not be consumed
    ready = Future()
    ready.set_result(None)  # startup already finished

    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    start = time.monotonic()
    worker._interrupt_native_call(thread, threading.Event(), ready)
    elapsed = time.monotonic() - start
    stop.set()
    thread.join()
    assert elapsed < 0.1, "already-done startup must stop the interrupt immediately"
    assert signalled == []


def test_interrupt_native_call_stops_when_ready_completes_during_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    signalled: list[Any] = []
    monkeypatch.setattr(worker.signal, "pthread_kill", lambda ident, signum: signalled.append(ident))
    monkeypatch.setattr(worker, "_TP_INTERRUPT_GRACE", 30.0)
    ready = Future()

    def complete_ready() -> None:
        time.sleep(0.05)
        ready.set_result(None)

    threading.Thread(target=complete_ready).start()
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    start = time.monotonic()
    worker._interrupt_native_call(thread, threading.Event(), ready)  # ready completes mid-loop
    elapsed = time.monotonic() - start
    stop.set()
    thread.join()
    assert elapsed < 1.0, "must stop as soon as startup completes, well before the 30s grace"
    assert signalled == []
