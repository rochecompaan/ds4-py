import ctypes
import fcntl
import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never, cast

import pytest
from contract import CONTRACT, check_snapshot_restore_matches_rebuild

from ds4py._native.api import (
    InstanceLock,
    LibNative,
    engine_lock_path,
    engine_options,
    lock_path,
    validate_engine_config,
)
from ds4py._native.loader import load_library
from ds4py._native.modelcheck import NATIVE_REFUSED, PYTHON_ERROR, exit_error
from ds4py._native.protocol import (
    MISTRAL5_FLASH_MODEL_ID,
    MISTRAL5_MINI_MODEL_ID,
    MISTRAL5_NANO_MODEL_ID,
    EngineConfig,
    ModelInspection,
    ThinkMode,
    TpConfig,
    family_of,
)
from ds4py._native.structs import ABI_PROFILE_V1, ABI_PROFILE_V2, EngineOptions, LegacyEngineOptions
from ds4py.engine.sampling import SamplingPolicy
from ds4py.errors import (
    AbiMismatch,
    EmptyPromptError,
    EngineError,
    EngineLockedError,
    ModelFileError,
)


def test_instance_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DS4_LOCK_FILE", raising=False)
    assert lock_path() == Path("/tmp/ds4.lock")
    path = tmp_path / "ds4.lock"
    monkeypatch.setenv("DS4_LOCK_FILE", str(path))
    assert (lock_path(), engine_lock_path()) == (path, tmp_path / "ds4.lock.engine")
    with Path(path).open("w") as held:
        held.write("4242")
        held.flush()
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(EngineLockedError, match=rf"{re.escape(str(path))}.*pid 4242"):
            InstanceLock.acquire(path)
    with InstanceLock.acquire(path):
        assert path.read_text() == f"{os.getpid()}\n"  # a C tool's refusal names this process
        with pytest.raises(EngineLockedError):  # a second descriptor conflicts, as ds4's would
            InstanceLock.acquire(path)
    InstanceLock.acquire(path).close()  # closing released it


def test_exit_error() -> None:
    m, lk = Path("/m.gguf"), Path("/tmp/ds4.lock.engine")
    assert exit_error(0, "", m, lk) is None
    e = exit_error(1, "ds4: loading\nds4: only GGUF v3 is supported\n", m, lk)
    assert type(e) is ModelFileError and "/m.gguf" in str(e) and str(e).endswith("only GGUF v3 is supported")
    e = exit_error(
        2,
        "ds4: another ds4 process is already running (pid 7); refusing to start\n",
        m,
        lk,
    )
    assert type(e) is EngineLockedError and str(lk) in str(e) and "pid 7" in str(e)
    assert type(exit_error(NATIVE_REFUSED, "ds4: V4.1 vision requires Metal\n", m, lk)) is EngineError
    tb = "Traceback (most recent call last):\n  ...\nImportError: no module named ds4py\n"
    for status in (
        1,
        2,
        NATIVE_REFUSED,
        PYTHON_ERROR,
        -9,
    ):  # no ds4 line: not a ds4 refusal
        e = exit_error(status, tb, m, lk)
        assert type(e) is EngineError and "ImportError" in str(e)


@pytest.mark.parametrize("profile", [ABI_PROFILE_V1, ABI_PROFILE_V2])
def test_modelcheck_child_forwards_the_manifest_profile(monkeypatch: pytest.MonkeyPatch, profile: str) -> None:
    from types import SimpleNamespace

    from ds4py._native import api, loader, modelcheck

    seen = []

    original = api.engine_options

    def spy(config: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["profile"])
        return original(config, **kwargs)

    lib = SimpleNamespace(manifest=SimpleNamespace(abi_profile=profile))
    monkeypatch.setattr(loader, "load_library", lambda path: lib)
    monkeypatch.setattr(api, "engine_options", spy)
    lib.fn = lambda name: lambda *args: 0 if name == "ds4_engine_open" else None
    lib.has = lambda name: False
    assert modelcheck.main(["library", modelcheck._plain(EngineConfig(Path("model"), backend="cpu"))]) == 0
    assert seen == [profile]


def test_engine_options_selects_the_manifest_layout(tmp_path: Path) -> None:
    config = EngineConfig(Path("/m.gguf"))
    current = engine_options(config, profile=ABI_PROFILE_V2)
    legacy = engine_options(config, profile=ABI_PROFILE_V1)
    assert type(current) is EngineOptions and current.ngrams_in_ram is False
    assert type(legacy) is LegacyEngineOptions and not hasattr(legacy, "ngrams_in_ram")


def test_engine_options_requires_an_explicit_profile() -> None:
    with pytest.raises(TypeError, match="profile"):
        engine_options(EngineConfig(Path("/m.gguf")))  # ty: ignore[missing-argument]  # Pin the runtime requirement.


def test_engine_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    o = engine_options(
        EngineConfig(Path("/m.gguf"), ctx=4096, backend="rocm", threads=3),
        profile="ds4-v2-qwen4",
    )
    assert (
        o.model_path,
        o.backend,
        o.context_size,
        o.placement_ctx_hint,
        o.n_threads,
    ) == (
        b"/m.gguf",
        1,
        4096,
        4096,
        3,
    )
    assert (o.mtp_draft_tokens, o.mtp_margin, o.inspect_only) == (1, 3.0, False)
    assert engine_options(EngineConfig(Path("/m.gguf")), profile="ds4-v2-qwen4", inspect_only=True).inspect_only
    monkeypatch.chdir(tmp_path)
    assert EngineConfig(Path("m.gguf")).model == Path.cwd() / "m.gguf"  # absolute on the caller's thread
    with pytest.raises(ValueError, match="vulkan"):
        engine_options(EngineConfig(Path("/m"), backend="vulkan"), profile="ds4-v2-qwen4")


def test_engine_options_embedded_mtp_defaults_off() -> None:
    config = EngineConfig(Path("/model.gguf"))
    assert engine_options(config, profile="ds4-v2-qwen4").glm_mtp is False
    assert engine_options(config, profile="ds4-v1").glm_mtp is False
    assert engine_options(EngineConfig(Path("/model.gguf"), mtp=True), profile="ds4-v2-qwen4").glm_mtp is True


def test_engine_options_mtp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = EngineConfig(Path("model.gguf"), mtp_path=Path("drafter.gguf"))
    assert config.mtp_path == tmp_path / "drafter.gguf"  # absolute on the caller's thread
    assert engine_options(config, profile="ds4-v2-qwen4").mtp_path == os.fsencode(tmp_path / "drafter.gguf")
    assert engine_options(EngineConfig(Path("model.gguf")), profile="ds4-v2-qwen4").mtp_path is None


@pytest.mark.parametrize("draft_tokens", [0, 1, 7])
def test_engine_options_mtp_draft_tokens(draft_tokens: int) -> None:
    config = EngineConfig(Path("/model.gguf"), mtp_draft_tokens=draft_tokens)
    assert engine_options(config, profile="ds4-v2-qwen4").mtp_draft_tokens == draft_tokens


def test_engine_options_forwards_memory_and_ssd_fields(tmp_path: Path) -> None:
    config = EngineConfig(
        Path("/m.gguf"),
        backend="metal",
        vision_path=tmp_path / "vision.gguf",
        prefill_chunk=2048,
        ssd_streaming=True,
        ssd_streaming_cold=True,
        ssd_cache_experts=4,
        ssd_cache_bytes=1 << 30,
        ssd_full_layers=12,
        ssd_preload_experts=6,
    )
    o = engine_options(config, profile="ds4-v2-qwen4")
    assert o.vision_path == os.fsencode(tmp_path / "vision.gguf")
    assert o.prefill_chunk == 2048
    assert o.ssd_streaming is True
    assert o.ssd_streaming_cold is True
    assert o.ssd_streaming_cache_experts == 4
    assert o.ssd_streaming_cache_bytes == 1 << 30
    assert o.ssd_streaming_full_layers == 12
    assert o.ssd_streaming_full_layers_set is True
    assert o.ssd_streaming_preload_experts == 6


def test_engine_options_ssd_full_layers_none_versus_zero() -> None:
    o = engine_options(EngineConfig(Path("/m.gguf")), profile="ds4-v2-qwen4")
    assert o.ssd_streaming_full_layers == 0
    assert o.ssd_streaming_full_layers_set is False
    o = engine_options(
        EngineConfig(Path("/m.gguf"), backend="metal", ssd_streaming=True, ssd_full_layers=0),
        profile="ds4-v2-qwen4",
    )
    assert o.ssd_streaming_full_layers == 0
    assert o.ssd_streaming_full_layers_set is True


def test_engine_options_explicit_zeros_survive() -> None:
    o = engine_options(
        EngineConfig(
            Path("/m.gguf"),
            backend="metal",
            ssd_streaming=True,
            prefill_chunk=0,
            ssd_cache_experts=0,
            ssd_cache_bytes=0,
            ssd_preload_experts=0,
        ),
        profile="ds4-v2-qwen4",
    )
    assert o.prefill_chunk == 0
    assert o.ssd_streaming_cache_experts == 0
    assert o.ssd_streaming_cache_bytes == 0
    assert o.ssd_streaming_preload_experts == 0


def test_engine_options_defaults_for_new_fields() -> None:
    o = engine_options(EngineConfig(Path("/m.gguf")), profile="ds4-v2-qwen4")
    assert o.vision_path is None
    assert o.prefill_chunk == 0
    assert o.ssd_streaming is False
    assert o.ssd_streaming_cold is False
    assert o.ssd_streaming_cache_experts == 0
    assert o.ssd_streaming_cache_bytes == 0
    assert o.ssd_streaming_full_layers == 0
    assert o.ssd_streaming_full_layers_set is False
    assert o.ssd_streaming_preload_experts == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prefill_chunk", -1),
        ("ssd_cache_experts", -1),
        ("ssd_cache_bytes", -1),
        ("ssd_preload_experts", -1),
        ("prefill_chunk", 1 << 32),
        ("ssd_cache_experts", 1 << 32),
        ("ssd_full_layers", 1 << 32),
        ("ssd_preload_experts", 1 << 32),
    ],
)
def test_validate_engine_config_rejects_out_of_range(field: str, value: int) -> None:
    overrides: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=field):
        validate_engine_config(EngineConfig(Path("/m"), **overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"ssd_streaming_cold": True},
        {"ssd_cache_experts": 4},
        {"ssd_cache_bytes": 1024},
        {"ssd_full_layers": 0},
        {"ssd_full_layers": 4},
        {"ssd_preload_experts": 2},
    ],
)
def test_validate_engine_config_rejects_ssd_options_without_streaming(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="ssd-streaming"):
        validate_engine_config(EngineConfig(Path("/m"), **overrides))


def test_validate_engine_config_rejects_ssd_streaming_on_cpu() -> None:
    with pytest.raises(ValueError, match="ssd-streaming"):
        validate_engine_config(EngineConfig(Path("/m"), backend="cpu", ssd_streaming=True))


def test_validate_engine_config_accepts_defaults_and_metal_streaming() -> None:
    validate_engine_config(EngineConfig(Path("/m")))
    validate_engine_config(
        EngineConfig(
            Path("/m"),
            backend="metal",
            ssd_streaming=True,
            ssd_streaming_cold=True,
            ssd_cache_experts=4,
            ssd_cache_bytes=1 << 30,
            ssd_full_layers=0,
            ssd_preload_experts=6,
        )
    )


def test_modelcheck_plain_round_trips_memory_and_ssd_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ds4py._native import modelcheck

    monkeypatch.chdir(tmp_path)
    config = EngineConfig(
        Path("m.gguf"),
        ctx=4096,
        backend="metal",
        threads=3,
        mtp_path=Path("drafter.gguf"),
        mtp_draft_tokens=5,
        mtp=True,
        vision_path=Path("vision.gguf"),
        prefill_chunk=2048,
        ssd_streaming=True,
        ssd_streaming_cold=True,
        ssd_cache_experts=4,
        ssd_cache_bytes=1 << 30,
        ssd_full_layers=12,
        ssd_preload_experts=6,
    )
    assert modelcheck._config_from_plain(modelcheck._plain(config)) == config


def test_modelcheck_plain_round_trips_tp_config() -> None:
    from ds4py._native import modelcheck
    from ds4py._native.tp import tp_config_from_mapping, tp_config_to_mapping

    config = EngineConfig(
        Path("/m.gguf"),
        backend="metal",
        tp=TpConfig(role="leader", listen_host="127.0.0.1", listen_port=7000, transport="rdma", rdma_device="rdma0"),
    )
    round_tripped = modelcheck._config_from_plain(modelcheck._plain(config))
    assert round_tripped.tp == config.tp
    # The child codec is the single strict boundary, not a divergent copy.
    payload = json.loads(modelcheck._plain(config))
    assert payload["tp"] == tp_config_to_mapping(config.tp)
    assert modelcheck._config_from_plain(modelcheck._plain(config)).tp == tp_config_from_mapping(
        tp_config_to_mapping(config.tp)
    )


def test_modelcheck_config_from_plain_rejects_non_int_ssd_full_layers() -> None:
    from ds4py._native import modelcheck

    payload = json.loads(modelcheck._plain(EngineConfig(Path("/m"))))
    payload["ssd_full_layers"] = "12"
    with pytest.raises(TypeError, match="ssd_full_layers"):
        modelcheck._config_from_plain(json.dumps(payload))


def test_invalid_ssd_config_fails_before_parent_open(
    stub_engine: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ds4py._native import api

    engine, _ = stub_engine
    engine._lib.manifest = SimpleNamespace(
        abi_profile="ds4-v2-qwen4",
        backend="cpu",
        live_checks={},
        source_commit="test",
        library_sha256="0" * 64,
        metal_sources={},
    )
    inspected = []
    monkeypatch.setattr(
        api, "inspect_model", lambda *args: inspected.append(args) or ModelInspection(is_mistral5=False)
    )
    opened = []
    monkeypatch.setitem(engine._lib._functions, "ds4_engine_open", lambda *a: opened.append(a))
    native = LibNative(engine._lib)
    with pytest.raises(ValueError, match="ssd-streaming"):
        native.open_engine(EngineConfig(tmp_path / "model", backend="cpu", ssd_streaming=True))
    assert inspected == []
    assert opened == []
    InstanceLock.acquire(tmp_path / "native.lock").close()


def test_native_eval_speculative_uses_exact_native_contract(stub_engine: Any) -> None:
    engine, handle = stub_engine
    session = engine.create_session(64)
    session.sync([5, 6])
    rng = ctypes.c_uint64(9)
    policy = SamplingPolicy(temperature=0.5, top_k=7, top_p=0.75, min_p=0.25)
    assert session.eval_speculative(7, 3, 0, policy, rng) == [7, 8, 9]
    handle.stub_speculative_call.restype = ctypes.c_char_p
    assert handle.stub_speculative_call() == b"7,3,0,0.50,7,0.75,0.25,9,17"
    handle.stub_speculative_status(-1)
    with pytest.raises(EngineError, match="speculative rejected"):
        session.eval_speculative(7, 3, 0, policy, rng)
    handle.stub_speculative_status(0)
    assert session.eval_speculative(7, 3, 0, policy, rng) == []


def test_modelcheck_forwards_embedded_mtp(monkeypatch: pytest.MonkeyPatch) -> None:
    from ds4py._native import modelcheck

    seen = []

    def run(command: list[str], **kwargs: Any) -> Any:
        seen.append(command)
        return SimpleNamespace(returncode=0, stderr="", stdout='{"is_mistral5": false}')

    monkeypatch.setattr(modelcheck.subprocess, "run", run)
    result = modelcheck.inspect_model(Path("libds4.so"), EngineConfig(Path("m.gguf"), mtp=True), Path("lock"))
    assert result == ModelInspection(is_mistral5=False)
    assert modelcheck._config_from_plain(seen[0][-1]).mtp is True


def test_mtp_path_lifetime(stub_engine: Any, tmp_path: Path) -> None:
    import gc

    from ds4py._native.api import NativeEngine

    engine, _ = stub_engine
    options = engine_options(
        EngineConfig(tmp_path / "model.gguf", mtp_path=tmp_path / "drafter.gguf"),
        profile="ds4-v2-qwen4",
    )
    opened = NativeEngine(engine._lib, 0x1234, options, InstanceLock.acquire(tmp_path / "mtp.lock"))
    encoded_path = os.fsencode(tmp_path / "drafter.gguf")
    try:
        del options
        gc.collect()
        assert opened._options.mtp_path == encoded_path
        objects = opened._options._objects
        assert objects is not None
        assert encoded_path in objects.values()
    finally:
        opened.close()


@pytest.mark.build
def test_open_failures_become_exceptions(
    built_upstream: Any,
    fresh_loader: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = tmp_path / "ds4.lock"
    monkeypatch.setenv("DS4_LOCK_FILE", str(lock))
    native = LibNative(load_library(built_upstream[0]))
    assert native.parse_think_level("42") == 1042 and native.parse_think_level("high") is None
    assert native.think_mode_for_context(ThinkMode.MAX, 4096) == ThinkMode.HIGH
    (tmp_path / "v0.gguf").write_bytes(b"GGUF" + bytes(60))  # GGUF version 0
    for model, text in [
        ("missing.gguf", "cannot open model"),
        ("v0.gguf", "only GGUF v3"),
    ]:
        with pytest.raises(ModelFileError, match=text):  # ds4 exit()s; only the child dies
            native.open_engine(EngineConfig(tmp_path / model))
    with InstanceLock.acquire(lock), pytest.raises(EngineLockedError):  # another holder of the real lock
        native.open_engine(EngineConfig(tmp_path / "v0.gguf"))
    with InstanceLock.acquire(engine_lock_path()), pytest.raises(EngineLockedError, match="already running"):
        native.open_engine(EngineConfig(tmp_path / "v0.gguf"))
    InstanceLock.acquire(lock).close()  # the failed opens released it


@pytest.mark.live
@pytest.mark.parametrize("check", CONTRACT, ids=lambda f: f.__name__)
def test_contract_live(live_engine: Any, check: Any) -> None:
    if check is check_snapshot_restore_matches_rebuild and not live_engine._test_native.restore_enabled:
        pytest.skip("snapshot restore disabled by live checks")
    check(
        live_engine,
        live_engine.tokenize("The quick brown fox jumps over the lazy dog. " * 2),
    )


@pytest.fixture(scope="module")
def live_engine() -> Iterator[Any]:
    model = os.environ.get("DS4_TEST_MODEL")
    if model is None or model == "":
        pytest.skip("DS4_TEST_MODEL is not set")
    native = LibNative(load_library())
    previous = os.environ.get("DS4_LOCK_FILE")
    engine = native.open_engine(EngineConfig(Path(model), ctx=4096, backend=native.backend))
    cast("Any", engine)._test_native = native
    cast("Any", engine)._test_lock_env = previous
    yield engine
    engine.close()


@pytest.mark.live
def test_token_text_live(live_engine: Any) -> None:
    assert b"".join(live_engine.token_text(t) for t in live_engine.tokenize("Hello world")) == b"Hello world"


@pytest.mark.live
def test_lock_lifetime_live(live_engine: Any) -> None:
    assert os.environ.get("DS4_LOCK_FILE") == live_engine._test_lock_env
    with pytest.raises(EngineLockedError):
        InstanceLock.acquire(lock_path())


def test_session_abi_and_ownership(stub_engine: Any) -> None:
    import ctypes

    from ds4py._native.protocol import SyncStatus

    engine, c = stub_engine
    session = engine.create_session(64)
    events = []
    assert session.sync([1, 2, 3], progress=lambda *e: events.append(e)) is SyncStatus.DONE
    assert events == [("prefill_display", 0, 3), ("prefill_chunk", 3, 3)]
    assert c.stub_clears() == 3
    tokens = session.tokens()
    session.sync([9])
    assert tokens == [1, 2, 3] and session.tokens() == [9]
    rng = ctypes.c_uint64(10)
    assert session.sample(0.5, 7, 0.75, 0.25, rng) == 42 and rng.value == 18
    from array import array

    values = array("f", [0.0]) * engine.info().vocab_size
    session.copy_logits(values)
    assert list(values[:4]) == [0.0, 1.0, 2.0, 3.0]
    values[7] = 9.5
    session.set_logits(values)
    copied = array("f", [0.0]) * len(values)
    session.copy_logits(copied)
    assert copied[7] == pytest.approx(9.5)
    c.stub_copy_logits_result(0)
    with pytest.raises(EngineError, match="copy_logits failed"):
        session.copy_logits(values)
    c.stub_copy_logits_result(256)
    doubles = array("d", [1.0]) * len(values)
    session.set_logits(doubles)
    session.copy_logits(values)
    assert list(values) == pytest.approx([1.0] * len(values))
    with pytest.raises(TypeError, match="contiguous float32"):
        session.copy_logits(doubles)
    with pytest.raises(TypeError, match="contiguous float32"):
        session.copy_logits(memoryview(array("f", [0.0]) * 512)[::2])
    strided_source = array("f", [0.0]) * 512
    strided_source[::2] = array("f", [2.0]) * 256
    session.set_logits(memoryview(strided_source)[::2])
    session.copy_logits(values)
    assert list(values) == pytest.approx([2.0] * len(values))
    for bad in (array("f", [0.0]), array("f", [0.0]) * (len(values) + 1)):
        with pytest.raises(ValueError, match="vocabulary size"):
            session.copy_logits(bad)
        with pytest.raises(ValueError, match="vocabulary size"):
            session.set_logits(bad)
    assert engine.tokenize("text") == [7, 9]
    assert engine.token_text(7) == b"a\0b"
    snap = session.save_snapshot()
    assert snap.nbytes == 4
    session.load_snapshot(snap)
    snap.close()
    snap.close()
    assert c.stub_snapshots() == 1
    with pytest.raises(EngineError, match="closed"):
        session.load_snapshot(snap)
    assert session.file_payloads_supported() is True
    session.close()
    session.close()
    assert c.stub_frees() == 1
    with pytest.raises(EngineError, match="closed"):
        session.tokens()
    with pytest.raises(EngineError, match="closed"):
        session.file_payloads_supported()


def test_callbacks_errors_and_thread_confinement(stub_engine: Any) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from ds4py._native.protocol import SyncStatus

    engine, c = stub_engine
    session = engine.create_session(64)
    for kind in ("progress", "cancel"):
        error = RuntimeError(kind)

        def fail(*args: Any, error: RuntimeError = error) -> Never:
            raise error

        with pytest.raises(RuntimeError) as caught:
            session.sync([1], **{kind: fail})
        assert caught.value is error
    assert c.stub_clears() == 6
    assert session.sync([1], cancel=lambda: True) is SyncStatus.INTERRUPTED
    with pytest.raises(EmptyPromptError, match="empty prompt"):
        session.sync([])
    with pytest.raises(EngineError, match="eval rejected"):
        session.eval(8)
    assert c.stub_clears() == 12
    with ThreadPoolExecutor(1) as pool:
        for method in (
            session.tokens,
            session.file_payloads_supported,
            session.close,
            session.save_snapshot,
            engine.eos,
            engine.close,
        ):
            with pytest.raises(AssertionError, match="another thread"):
                pool.submit(method).result()
    assert c.stub_snapshots() == 0
    engine.close()
    assert c.stub_frees() == 1


def test_session_finalizer_frees(stub_engine: Any) -> None:
    import gc

    engine, c = stub_engine
    session = engine.create_session(64)
    del session
    gc.collect()
    assert c.stub_frees() == 1


@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_open_environment_and_failure_cleanup(
    stub_engine: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: Any
) -> None:
    import ctypes
    from types import SimpleNamespace

    from ds4py._native import api

    engine, c = stub_engine
    lib = engine._lib
    (tmp_path / "metal").mkdir()
    (tmp_path / "metal" / "moe.metal").write_bytes(b"moe")
    (tmp_path / "metal" / "flash_attn.metal").write_bytes(b"flash")
    lib.manifest = SimpleNamespace(
        abi_profile="ds4-v2-qwen4",
        backend=backend,
        live_checks={"restore": {"ok": False}},
        source_path=str(tmp_path / "deleted-checkout"),
        source_commit="test",
        library_sha256="0" * 64,
        metal_sources={
            "metal/moe.metal": hashlib.sha256(b"moe").hexdigest(),
            "metal/flash_attn.metal": hashlib.sha256(b"flash").hexdigest(),
        },
    )
    seen = []
    original_open = lib.fn("ds4_engine_open")

    def observe(*args: Any) -> Any:
        seen.append({k: os.environ.get(k) for k in ("DS4_METAL_MOE_SOURCE", "DS4_METAL_FLASH_ATTN_SOURCE")})
        return original_open(*args)

    monkeypatch.setitem(lib._functions, "ds4_engine_open", observe)
    native = LibNative(lib)
    assert not native.restore_enabled
    monkeypatch.setattr(
        api, "inspect_model", lambda *args: ModelInspection(is_mistral5=False)
    )  # actual child refusal is covered by CPU build test
    lock = tmp_path / "open.lock"
    monkeypatch.setenv("DS4_LOCK_FILE", str(lock))
    override = tmp_path / "user-override.metal"
    override.write_bytes(b"moe")
    monkeypatch.setenv("DS4_METAL_MOE_SOURCE", str(override))
    monkeypatch.delenv("DS4_METAL_FLASH_ATTN_SOURCE", raising=False)
    environment = dict(os.environ)
    before = Path.cwd()
    opened = native.open_engine(EngineConfig(Path("model"), backend=backend))
    c.stub_opened_lock.restype = ctypes.c_char_p
    assert c.stub_opened_lock() == os.fsencode(tmp_path / "open.lock.engine")
    assert Path.cwd() == before
    assert seen[-1] == {
        "DS4_METAL_MOE_SOURCE": str(override),
        "DS4_METAL_FLASH_ATTN_SOURCE": str(tmp_path.resolve() / "metal/flash_attn.metal")
        if backend == "metal"
        else None,
    }
    assert dict(os.environ) == environment
    with pytest.raises(EngineLockedError):
        InstanceLock.acquire(lock)
    opened.close()
    with pytest.raises(EngineError, match="ds4_engine_open failed"):
        native.open_engine(EngineConfig(Path("model"), ctx=13, backend=backend))
    assert dict(os.environ) == environment
    InstanceLock.acquire(lock).close()
    monkeypatch.delenv("DS4_LOCK_FILE")
    monkeypatch.setattr(api, "lock_path", lambda: lock)
    native.open_engine(EngineConfig(Path("model"), backend=backend)).close()
    assert "DS4_LOCK_FILE" not in os.environ


@pytest.fixture
def metal_native(stub_engine: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from types import SimpleNamespace

    from ds4py._native import api

    engine, _ = stub_engine
    lib = engine._lib
    (tmp_path / "metal").mkdir()
    shader = tmp_path / "metal/dense.metal"
    shader.write_bytes(b"first bundle")
    lib.manifest = SimpleNamespace(
        abi_profile="ds4-v2-qwen4",
        backend="metal",
        live_checks={},
        source_path="/deleted/checkout",
        source_commit="test",
        library_sha256="0" * 64,
        metal_sources={"metal/dense.metal": hashlib.sha256(b"first bundle").hexdigest()},
    )
    monkeypatch.setattr(api, "inspect_model", lambda *args: ModelInspection(is_mistral5=False))
    monkeypatch.setenv("DS4_LOCK_FILE", str(tmp_path / "native.lock"))
    monkeypatch.delenv("DS4_METAL_DENSE_SOURCE", raising=False)
    return LibNative(lib), shader


def test_metal_environment_restored_on_python_exception(
    metal_native: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native, _ = metal_native
    before = dict(os.environ)

    def fail(*args: Any) -> Never:
        assert os.environ["DS4_METAL_DENSE_SOURCE"] == str(tmp_path.resolve() / "metal/dense.metal")
        raise RuntimeError("open raised")

    monkeypatch.setitem(native.lib._functions, "ds4_engine_open", fail)
    with pytest.raises(RuntimeError, match="open raised"):
        native.open_engine(EngineConfig(tmp_path / "model", backend="metal"))
    assert dict(os.environ) == before
    InstanceLock.acquire(tmp_path / "native.lock").close()


def test_later_metal_open_uses_another_bundle(
    metal_native: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native, shader = metal_native
    original_open = native.lib.fn("ds4_engine_open")
    seen = []

    def observe(*args: Any) -> Any:
        seen.append(os.environ["DS4_METAL_DENSE_SOURCE"])
        return original_open(*args)

    monkeypatch.setitem(native.lib._functions, "ds4_engine_open", observe)
    native.open_engine(EngineConfig(tmp_path / "model", backend="metal")).close()
    second = tmp_path / "second"
    (second / "metal").mkdir(parents=True)
    (second / "metal/dense.metal").write_bytes(b"second bundle")
    native.lib.path = second / "stub.so"
    native.lib.manifest.metal_sources = {"metal/dense.metal": hashlib.sha256(b"second bundle").hexdigest()}
    native.open_engine(EngineConfig(tmp_path / "model", backend="metal")).close()
    assert seen == [str(shader.resolve()), str(second.resolve() / "metal/dense.metal")]
    assert "DS4_METAL_DENSE_SOURCE" not in os.environ


@pytest.mark.parametrize("change", ["bundle", "override"])
def test_open_rechecks_shader_files_after_library_load(
    metal_native: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Any
) -> None:
    native, shader = metal_native
    target = shader
    if change == "override":
        target = tmp_path / "override.metal"
        target.write_bytes(shader.read_bytes())
        monkeypatch.setenv("DS4_METAL_DENSE_SOURCE", str(target))
    target.write_bytes(b"wrong after library load")
    before = dict(os.environ)
    monkeypatch.setitem(
        native.lib._functions,
        "ds4_engine_open",
        lambda *a: pytest.fail("native open called"),
    )
    with pytest.raises(AbiMismatch, match="ds4py build"):
        native.open_engine(EngineConfig(tmp_path / "model", backend="metal"))
    assert dict(os.environ) == before
    InstanceLock.acquire(tmp_path / "native.lock").close()


def test_qwen4_info_capabilities_are_read_when_symbols_exist(stub_qwen4_engine: Any) -> None:
    engine, _ = stub_qwen4_engine
    info = engine.info()
    assert info.is_qwen4_35b is True
    assert info.mtp_exact_sampling is True
    assert info.has_speculative is True


def test_mistral5_info_reads_optional_bindings(stub_mistral5_engine: Any) -> None:
    engine, _ = stub_mistral5_engine
    info = engine.info()
    assert info.is_mistral5 is True
    assert info.mistral5_model_id == "mistral-5-nano"
    assert info.family == "mistral5"
    # The embedded Mistral predictor reports two draft rows when enabled; the
    # decode-step selector requires mtp_draft_tokens > 1 to leave PlainStep.
    assert info.mtp_draft_tokens == 2
    assert info.has_speculative is True


def test_mistral5_model_id_constants_are_pinned() -> None:
    assert MISTRAL5_NANO_MODEL_ID == 8
    assert MISTRAL5_FLASH_MODEL_ID == 9
    assert MISTRAL5_MINI_MODEL_ID == 10


def test_modelcheck_child_reports_native_mistral5(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ds4py._native import loader, modelcheck

    lib = SimpleNamespace(manifest=SimpleNamespace(abi_profile="ds4-v2-qwen4"))
    lib.fn = lambda name: (
        lambda *args: 1 if name == "ds4_engine_is_mistral5" else (0 if name == "ds4_engine_open" else None)
    )
    lib.has = lambda name: name == "ds4_engine_is_mistral5"
    monkeypatch.setattr(loader, "load_library", lambda path: lib)
    payload = modelcheck._plain(EngineConfig(Path("model"), backend="cpu"))
    assert modelcheck.main(["library", payload]) == 0
    assert json.loads(capsys.readouterr().out) == {"is_mistral5": True}


def test_stub_info_separates_qwen4_identity_from_speculative_symbol(stub_engine: Any) -> None:
    legacy, _ = stub_engine
    info = legacy.info()
    assert info.is_qwen4_35b is False
    assert info.mtp_exact_sampling is False
    assert info.has_speculative is True


@pytest.mark.parametrize("profile", [ABI_PROFILE_V1, ABI_PROFILE_V2])
def test_open_engine_forwards_the_manifest_profile(
    stub_engine: Any, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    from types import SimpleNamespace

    from ds4py._native import api

    engine, _ = stub_engine
    engine._lib.manifest = SimpleNamespace(
        abi_profile=profile,
        backend="cpu",
        live_checks={},
        source_commit="test",
        library_sha256="0" * 64,
        metal_sources={},
    )
    monkeypatch.setattr(api, "inspect_model", lambda *args: ModelInspection(is_mistral5=False))
    original = api.engine_options
    seen = []

    def spy(config: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["profile"])
        return original(config, **kwargs)

    monkeypatch.setattr(api, "engine_options", spy)
    native = LibNative(engine._lib)
    native.open_engine(EngineConfig(Path("model"), backend="cpu")).close()
    assert seen == [profile]


def test_mellum_identity_is_optional_and_precedes_qwen(stub_engine: Any, stub_mellum_engine: Any) -> None:
    legacy, _ = stub_engine
    mellum, _ = stub_mellum_engine
    assert legacy.info().is_mellum is False
    assert legacy.info().family == "glm"
    assert mellum.info().is_mellum is True
    assert mellum.info().is_qwen4 is True
    assert mellum.info().family == "hermes"


@pytest.mark.parametrize(
    ("deepseek41", "glm", "qwen", "expected"),
    [
        (True, True, True, "deepseek41"),
        (False, True, True, "glm"),
        (False, False, True, "qwen"),
        (False, False, False, "deepseek4"),
    ],
)
def test_existing_family_precedence_is_unchanged(deepseek41: bool, glm: bool, qwen: bool, expected: str) -> None:
    assert family_of(deepseek41=deepseek41, glm=glm, qwen=qwen) == expected
    assert family_of(deepseek41=deepseek41, glm=glm, qwen=qwen, mellum=False) == expected


def test_mellum_family_precedes_qwen() -> None:
    assert family_of(deepseek41=False, glm=False, qwen=True, mellum=True) == "hermes"


def test_mistral5_family_precedes_the_deepseek_fallback() -> None:
    assert family_of(deepseek41=False, glm=False, qwen=False, mistral5=True) == "mistral5"
    assert family_of(deepseek41=True, glm=True, qwen=True, mistral5=True) == "mistral5"


def test_mistral_mtp_path_rejected_before_parent_open(
    stub_engine: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from ds4py._native import api

    engine, _ = stub_engine
    monkeypatch.setenv("DS4_LOCK_FILE", str(tmp_path / "native.lock"))
    engine._lib.manifest = SimpleNamespace(
        abi_profile="ds4-v2-qwen4",
        backend="cpu",
        live_checks={},
        source_commit="test",
        library_sha256="0" * 64,
        metal_sources={},
    )
    monkeypatch.setattr(api, "inspect_model", lambda *args: ModelInspection(is_mistral5=True))
    opened = []
    monkeypatch.setitem(engine._lib._functions, "ds4_engine_open", lambda *a: opened.append(a))
    native = LibNative(engine._lib)
    with pytest.raises(EngineError, match="embedded predictor"):
        native.open_engine(EngineConfig(tmp_path / "model", backend="cpu", mtp_path=tmp_path / "drafter"))
    assert opened == []
    InstanceLock.acquire(tmp_path / "native.lock").close()


def test_info_captured_once_on_open(stub_engine: Any) -> None:
    engine, c = stub_engine
    assert c.stub_info_reads() == 1
    first, second = engine.info(), engine.info()
    assert first is second
    assert (first.name, first.model_id, first.family, first.vocab_size) == (
        "stub-model",
        17,
        "glm",
        256,
    )
    assert c.stub_info_reads() == 1


@pytest.mark.parametrize("already_closed", [False, True])
def test_off_owner_gc_preserves_session_cleanup(
    stub_engine: Any, monkeypatch: pytest.MonkeyPatch, already_closed: Any
) -> None:
    import gc
    import sys
    import threading
    import weakref

    engine, c = stub_engine
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        session = engine.create_session(64)
        if already_closed:
            session.close()
        # Guarantee collection on the other thread even if callback cycles change.
        session._test_cycle = session
        ref = weakref.ref(session)
        del session
        collector = threading.Thread(target=gc.collect)
        collector.start()
        collector.join()
        assert ref() is None
        assert c.stub_frees() == int(already_closed)
        assert c.stub_wrong_thread_frees() == 0
        engine.close()
        engine.close()
        assert c.stub_frees() == 1
        assert c.stub_wrong_thread_frees() == 0
        assert unraisable == []
    finally:
        if was_enabled:
            gc.enable()


def test_failed_snapshot_save_frees_partial_allocation(stub_engine: Any) -> None:
    engine, c = stub_engine
    session = engine.create_session(64)
    c.stub_fail_snapshot(1)
    with pytest.raises(EngineError, match=r"^snapshot write rejected$"):
        session.save_snapshot()
    assert c.stub_snapshots() == 1
    c.stub_fail_snapshot(0)
    snap = session.save_snapshot()
    assert snap.nbytes == 4
    assert c.stub_snapshots() == 1  # successful save transfers ownership
    session.load_snapshot(snap)
    snap.close()
    snap.close()
    assert c.stub_snapshots() == 2


def test_weakref_engine_close_before_session_finalizer_frees_once(
    stub_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import sys
    import weakref

    engine, c = stub_engine
    calls, unraisable = [], []
    native_free = engine._lib.fn("ds4_session_free")
    native_close = engine._lib.fn("ds4_engine_close")
    freed = set()

    def guarded_free(raw: Any) -> None:
        calls.append(("session_free", raw))
        # Still perform the real C free, but intercept any duplicate attempt so
        # a regression reports an assertion instead of crashing pytest.
        if raw not in freed:
            freed.add(raw)
            native_free(raw)

    def recorded_close(raw: Any) -> None:
        calls.append(("engine_close", raw))
        native_close(raw)

    monkeypatch.setitem(engine._lib._functions, "ds4_session_free", guarded_free)
    monkeypatch.setitem(engine._lib._functions, "ds4_engine_close", recorded_close)
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        session = engine.create_session(64)
        raw, engine_raw = session.raw, engine.raw
        ref = weakref.ref(session, lambda _: engine.close())
        del session
        gc.collect()
        assert ref() is None
        assert calls == [("session_free", raw), ("engine_close", engine_raw)]
        assert c.stub_frees() == 1 and c.stub_wrong_thread_frees() == 0
        assert unraisable == []
        engine.close()
        assert calls == [("session_free", raw), ("engine_close", engine_raw)]
    finally:
        if was_enabled:
            gc.enable()
