import ctypes
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

import ds4py
from ds4py._native.fake import FakeNative
from ds4py._native.protocol import THINK_LEVEL_BASE, EngineConfig, ThinkMode
from ds4py.engine.sampling import Rng, SamplingPolicy
from ds4py.errors import EngineError

INFO = FakeNative().open_engine(EngineConfig(Path("f"))).info()


def test_glm_defaults_unless_set() -> None:
    glm = replace(INFO, family="glm", is_glm_dsa=True)
    assert SamplingPolicy.for_engine(glm) == SamplingPolicy(top_p=0.95, min_p=0.0)
    assert SamplingPolicy.for_engine(glm, min_p=0.1).min_p == 0.1
    assert SamplingPolicy.for_engine(INFO, temperature=0.0) == SamplingPolicy(temperature=0.0)
    assert SamplingPolicy.for_engine(glm, temperature=0.5, top_p=0.8, min_p=0.2, top_k=4, seed=0) == SamplingPolicy(
        0.5, 0.8, 0.2, 4, 0
    )


@pytest.mark.parametrize(
    ("model_id", "min_p"),
    [(8, 0.05), (9, 0.05), (10, 0.005)],
)
def test_mistral_fallback_min_p_by_model_id(model_id: int, min_p: float) -> None:
    mistral = replace(INFO, family="mistral5", is_mistral5=True, model_id=model_id)
    assert SamplingPolicy.for_engine(mistral).min_p == min_p
    assert SamplingPolicy.for_engine(mistral, min_p=0.1).min_p == 0.1


def test_mini_min_p_requires_mistral_identity() -> None:
    # A non-Mistral variant that happens to use ID 10 keeps the normal default.
    assert SamplingPolicy.for_engine(replace(INFO, model_id=10)).min_p == 0.05
    # Mistral identity + ID 10 selects the tight Mini default.
    mini = replace(INFO, family="mistral5", is_mistral5=True, model_id=10)
    assert SamplingPolicy.for_engine(mini).min_p == 0.005
    nano = replace(INFO, family="mistral5", is_mistral5=True, model_id=8)
    flash = replace(INFO, family="mistral5", is_mistral5=True, model_id=9)
    assert SamplingPolicy.for_engine(nano).min_p == 0.05
    assert SamplingPolicy.for_engine(flash).min_p == 0.05


def _qwen4_native() -> FakeNative:
    return FakeNative(
        info=replace(INFO, family="qwen", is_qwen4=True, is_qwen4_35b=True),
    )


def test_qwen4_sampling_defaults_and_explicit_overrides() -> None:
    with ds4py.open("f.gguf", native=_qwen4_native(), think=ThinkMode.HIGH, seed=1) as engine:
        assert engine.sampling_defaults == SamplingPolicy(
            temperature=1.0, top_p=ctypes.c_float(0.95).value, min_p=0.0, top_k=20, seed=1, presence_penalty=0.0
        )
        resolved = engine.configure_sampling(
            temperature=0.0,
            top_p=0.81,
            min_p=0.02,
            top_k=0,
            presence_penalty=0.25,
        )
        assert resolved == SamplingPolicy(
            temperature=0.0,
            top_p=ctypes.c_float(0.81).value,
            min_p=ctypes.c_float(0.02).value,
            top_k=0,
            seed=1,
            presence_penalty=0.25,
        )
        session = engine.session()
        session.set_think(ThinkMode.NONE)
        assert engine.sampling_defaults == resolved


def test_qwen4_set_think_recomputes_only_unset_defaults() -> None:
    with ds4py.open("f.gguf", native=_qwen4_native(), think=ThinkMode.HIGH) as engine:
        engine.configure_sampling(top_k=0)
        session = engine.session()
        session.set_think(ThinkMode.NONE)
        assert engine.sampling_defaults == SamplingPolicy(
            temperature=ctypes.c_float(0.7).value,
            top_p=ctypes.c_float(0.8).value,
            min_p=0.0,
            top_k=0,
            presence_penalty=1.5,
        )


def test_qwen4_sampling_falls_back_when_native_defaults_symbol_is_absent() -> None:
    native = _qwen4_native()
    native.absent.add("ds4_apply_qwen4_sampling_defaults")
    with ds4py.open("f.gguf", native=native, think=ThinkMode.HIGH) as engine:
        assert engine.info.has_qwen4_sampling_defaults is False
        assert engine.sampling_defaults == SamplingPolicy.for_engine(engine.info)


def test_qwen4_nonthinking_presence_reaches_native_begin() -> None:
    with ds4py.open("f.gguf", native=_qwen4_native(), think=ThinkMode.NONE) as engine:
        session = engine.session()
        session.append_user("hi")
        list(session.run_round(max_tokens=1))
        calls = session._worker.call(lambda e, s: list(cast("Any", s).calls)).result()
        assert calls.count(("begin_sampling", 1.5)) == 1


def test_sampling_seed_cannot_change_after_session_creation() -> None:
    with ds4py.open("f.gguf", native=FakeNative(), seed=1) as engine:
        engine.session()
        with pytest.raises(EngineError, match=r"seed.*before.*session"):
            engine.configure_sampling(seed=2)


def test_qwen4_numeric_think_level_is_rejected() -> None:
    with pytest.raises(EngineError, match=r"numeric think levels.*DeepSeek V4.1"):
        ds4py.open("f.gguf", native=_qwen4_native(), think=THINK_LEVEL_BASE + 7)
    with ds4py.open("f.gguf", native=_qwen4_native(), think=ThinkMode.HIGH) as engine:
        session = engine.session()
        with pytest.raises(EngineError, match=r"numeric think levels.*DeepSeek V4.1"):
            session.set_think(THINK_LEVEL_BASE + 1)
        assert engine.think == ThinkMode.HIGH


def test_qwen4_sampling_falls_back_when_optional_native_symbol_is_absent() -> None:
    native = _qwen4_native()
    native.absent.add("ds4_apply_qwen4_sampling_defaults")
    with ds4py.open("f.gguf", native=native, seed=3) as engine:
        assert engine.sampling_defaults == SamplingPolicy(seed=3)


def _mistral_native(model_id: int = 8, model_id_str: str = "mistral-5-nano") -> FakeNative:
    return FakeNative(
        info=replace(
            INFO,
            family="mistral5",
            is_mistral5=True,
            model_id=model_id,
            mistral5_model_id=model_id_str,
        ),
    )


@pytest.mark.parametrize(
    ("model_id", "model_id_str", "min_p"),
    [
        (8, "mistral-5-nano", 0.05),
        (9, "mistral-5-flash", 0.05),
        (10, "mistral-5-mini", 0.005),
    ],
)
def test_mistral_native_sampling_defaults_min_p(model_id: int, model_id_str: str, min_p: float) -> None:
    with ds4py.open(
        "f.gguf",
        native=_mistral_native(model_id, model_id_str),
        think=ThinkMode.HIGH,
        seed=1,
    ) as engine:
        assert engine.info.is_mistral5 and engine.info.has_native_sampling_defaults
        assert engine.sampling_defaults == SamplingPolicy(
            temperature=1.0,
            top_p=1.0,
            min_p=ctypes.c_float(min_p).value,
            top_k=0,
            seed=1,
        )


def test_mistral_explicit_zero_min_p_is_preserved() -> None:
    with ds4py.open(
        "f.gguf",
        native=_mistral_native(),
        think=ThinkMode.HIGH,
    ) as engine:
        engine.configure_sampling(min_p=0.0)
        assert engine.sampling_defaults.min_p == 0.0


def test_mistral_sampling_falls_back_without_native_defaults() -> None:
    native = _mistral_native()
    native.absent.add("ds4_apply_qwen4_sampling_defaults")
    with ds4py.open("f.gguf", native=native, think=ThinkMode.HIGH) as engine:
        assert engine.info.has_native_sampling_defaults is False
        assert engine.sampling_defaults == SamplingPolicy.for_engine(engine.info)


def test_rng_seed() -> None:
    assert Rng(7).state.value == 7
    assert Rng(None).state.value != 0 and Rng(0).state.value != 0
    rng = Rng(7)
    assert isinstance(rng.state, ctypes.c_uint64)
    ctypes.pointer(rng.state).contents.value = 8
    assert rng.state.value == 8


def test_rng_matches_native_seed_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.time", lambda: 100.75)
    monkeypatch.setattr("os.getpid", lambda: 2)
    monkeypatch.setattr("time.process_time_ns", lambda: 3)
    assert Rng(None).state.value == 8589934695
    monkeypatch.setattr("time.time", lambda: 0)
    monkeypatch.setattr("os.getpid", lambda: 0)
    monkeypatch.setattr("time.process_time_ns", lambda: 0)
    assert Rng(0).state.value == 1
    assert Rng(-1).state.value == 18446744073709551615
