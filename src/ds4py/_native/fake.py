"""Deterministic, thread-confined native handles for model-free tests."""

from __future__ import annotations

import struct
import threading
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

if TYPE_CHECKING:
    import ctypes as C

    from ds4py.engine.sampling import SamplingPolicy
    from ds4py.engine.vision import VisionSpan

from ds4py.errors import EmptyPromptError, EngineError, MissingBinding, VisionUnsupported

from . import fake_chat, structs, vision
from .bindings import all_bindings
from .protocol import (
    MISTRAL5_MINI_MODEL_ID,
    CancelFn,
    EngineConfig,
    EngineInfo,
    LibraryIdentity,
    ProgressFn,
    SamplingOptionsInput,
    Snapshot,
    SyncStatus,
    ThinkMode,
    VisionEmbedding,
)

FAKE_EOS = 0
PAYLOAD_MAGIC = b"DFKP"
PAYLOAD_VERSION = 1
PAYLOAD_STRIDE = 1024
PAYLOAD_HEADER = struct.Struct("<4sIII")
Script = Callable[[Sequence[int], Sequence[int]], int]


def encode_payload(tokens: Sequence[int]) -> bytes:
    """Encode a versioned token payload padded to the fake's declared byte size."""
    tokens = list(tokens)
    if not tokens:
        return b""
    raw = b"".join(struct.pack("<i", token) for token in tokens)
    size = PAYLOAD_STRIDE * len(tokens)
    encoded = (
        PAYLOAD_HEADER.pack(
            PAYLOAD_MAGIC,
            PAYLOAD_VERSION,
            len(tokens),
            zlib.crc32(raw),
        )
        + raw
    )
    return encoded + bytes(size - len(encoded))


def decode_payload(data: bytes, payload_bytes: int) -> list[int]:
    """Validate and decode a fake payload; never accept a corrupt token list."""
    if payload_bytes == 0:
        return []
    if len(data) != payload_bytes:
        raise EngineError(f"truncated payload: declared {payload_bytes} bytes, read {len(data)}")
    if payload_bytes % PAYLOAD_STRIDE:
        raise EngineError(f"corrupt payload: invalid size {payload_bytes}")
    if payload_bytes < PAYLOAD_HEADER.size:
        raise EngineError(f"corrupt payload: header is truncated at {payload_bytes} bytes")
    magic, version, count, checksum = PAYLOAD_HEADER.unpack_from(data)
    if magic != PAYLOAD_MAGIC:
        raise EngineError("corrupt payload: bad magic")
    if version != PAYLOAD_VERSION:
        raise EngineError(f"corrupt payload: unsupported version {version}")
    if count != payload_bytes // PAYLOAD_STRIDE:
        raise EngineError(f"corrupt payload: token count {count} does not match its size")
    end = PAYLOAD_HEADER.size + count * 4
    raw = data[PAYLOAD_HEADER.size : end]
    if data[end:] != bytes(payload_bytes - end):
        raise EngineError("corrupt payload: nonzero padding")
    if zlib.crc32(raw) != checksum:
        raise EngineError("corrupt payload: token checksum mismatch")
    return list(struct.unpack(f"<{count}i", raw))


def reply(text: bytes) -> Script:
    def next_token(prompt: Sequence[int], generated: Sequence[int]) -> int:
        return text[len(generated)] + 1 if len(generated) < len(text) else FAKE_EOS

    return next_token


class FakeClock:
    def __init__(self) -> None:
        self._time = 0.0

    def __call__(self) -> float:
        return self._time

    def advance(self, seconds: float) -> None:
        self._time += seconds


_DEFAULT_REPLY = reply(b"ok")


class FakeNative:
    backend = "cpu"

    def __init__(  # noqa: PLR0913 - The fake mirrors the native configuration surface.
        self,
        *,
        script: Script = _DEFAULT_REPLY,
        chunk: int = 4,
        clock: FakeClock | None = None,
        chunk_seconds: float = 0.0,
        bindings: Mapping[str, Callable[..., Any]] = {},
        absent: Iterable[str] = (),
        restore_enabled: bool = True,
        info: EngineInfo | None = None,
        payload_support: bool | None = None,
        library_identity: LibraryIdentity | None = None,
        speculative: Callable[..., Sequence[int]] | None = None,
    ) -> None:
        if chunk <= 0:
            raise ValueError("chunk must be positive")
        self.script, self.chunk = script, chunk
        self.clock = clock if clock is not None else FakeClock()
        self.chunk_seconds = chunk_seconds
        self.bindings, self.absent = dict(bindings), set(absent)
        self.bindings.setdefault("ds4_apply_qwen4_sampling_defaults", self._apply_sampling_defaults)
        self.restore_enabled = restore_enabled
        self.library_identity = (
            library_identity
            if library_identity is not None
            else LibraryIdentity(source_commit="fake", library_sha256="0" * 64)
        )
        self.payload_support = payload_support
        self.speculative = speculative
        self.sync_fail = 0
        self.encode_fail_after: int = -1
        self._encode_calls = 0
        self.payload_support_threads: list[int] = []
        self._vision_live: set[int] = set()
        self._info = (
            info
            if info is not None
            else EngineInfo(
                name="fake",
                model_id=0,
                family="deepseek4",
                is_deepseek41=False,
                is_glm_dsa=False,
                is_qwen4=False,
                has_vision=False,
                routed_quant_bits=0,
                mtp_draft_tokens=1,
                vocab_size=fake_chat.VOCAB_SIZE,
            )
        )

    def _apply_sampling_defaults(self, _engine: int, mode: int, options: Any) -> None:
        """Mirror the shared Qwen4/Mistral native sampling-helper behavior."""
        if self._info.is_mistral5:
            if not options.min_p_set:
                options.min_p = 0.005 if self._info.model_id == MISTRAL5_MINI_MODEL_ID else 0.05
            return
        thinking = mode != ThinkMode.NONE
        if not options.temperature_set:
            options.temperature = 1.0 if thinking else 0.7
        if not options.top_p_set:
            options.top_p = 0.95 if thinking else 0.8
        if not options.top_k_set:
            options.top_k = 20
        if not options.min_p_set:
            options.min_p = 0.0
        if not options.presence_penalty_set:
            options.presence_penalty = 0.0 if thinking else 1.5

    def open_engine(self, config: EngineConfig) -> FakeEngine:
        return FakeEngine(self, config)

    def bind(self, name: str) -> Callable[..., Any]:
        if name not in {binding.name for binding in all_bindings()}:
            raise MissingBinding(f"ds4py does not declare {name}")
        if name in self.absent:
            raise MissingBinding(f"{name} is absent from this library")
        return self.bindings[name]

    def parse_think_level(self, text: str) -> int | None:
        level = 0
        if not text:
            return None
        for char in text:
            if not "0" <= char <= "9" or level > 100:
                return None
            level = level * 10 + ord(char) - ord("0")
        return 1000 + level if level <= 100 else None

    def think_mode_for_context(self, mode: int, ctx: int) -> int:
        # ds4_think_mode_for_context exempts Mistral from the MAX->HIGH
        # downgrade at small context; other families keep the existing policy.
        if self._info.is_mistral5:
            return mode
        return ThinkMode.HIGH if mode == ThinkMode.MAX and ctx < 393216 else mode

    def encode_vision(self, data: bytes) -> FakeVisionEmbedding:
        """Produce a deterministic fake embedding; one owner until transferred."""
        if self.encode_fail_after >= 0 and self._encode_calls >= self.encode_fail_after:
            self._encode_calls += 1
            raise VisionUnsupported("encode rejected")
        self._encode_calls += 1
        fingerprint = sha256(data).digest()
        token_count = (len(data) % 16) + 1
        token = id(fingerprint)
        self._vision_live.add(token)
        return FakeVisionEmbedding(
            self,
            token,
            fingerprint=fingerprint,
            token_count=token_count,
            layout=1,
            grid_width=token_count,
            grid_height=1,
            width=1,
            height=1,
            content_width=1,
            content_height=1,
        )

    def _free_vision(self, token: int) -> None:
        if token not in self._vision_live:
            raise EngineError("fake vision embedding double-free")
        self._vision_live.remove(token)


class _Handle:
    def __init__(self) -> None:
        self.raw = id(self)
        self._thread = threading.get_ident()

    def _assert_thread(self) -> None:
        if threading.get_ident() != self._thread:
            raise AssertionError("fake handle used on another thread")

    def _check(self) -> None:
        self._assert_thread()
        if not self.raw:
            raise EngineError("fake handle is closed")


class FakeEngine(_Handle):
    def __init__(self, native: FakeNative, config: EngineConfig | None = None) -> None:
        super().__init__()
        config = config or EngineConfig(Path("f"))
        self._native = native
        has_defaults = "ds4_apply_qwen4_sampling_defaults" not in native.absent
        self._info = replace(
            native._info,
            has_native_sampling_defaults=has_defaults,
            has_qwen4_sampling_defaults=has_defaults,
        )
        self._sessions: set[FakeSession] = set()
        self.tp_bound = False

    def info(self) -> EngineInfo:
        self._check()
        return self._info

    def tokenize(self, text: str, *, rendered: bool = False) -> list[int]:
        self._check()
        if rendered:
            return fake_chat.tokenize_rendered(text)
        return [byte + 1 for byte in text.encode()]

    def apply_native_sampling_defaults(self, mode: int, options: SamplingOptionsInput) -> SamplingOptionsInput:
        self._check()
        native = structs.SamplingOptions(**asdict(options))
        self._native.bind("ds4_apply_qwen4_sampling_defaults")(self.raw, mode, native)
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
        self._check()
        if token == FAKE_EOS:
            return b"</s>"
        special = fake_chat.special_token_text(token)
        return special if special is not None else bytes([token - 1])

    def chat_begin(self) -> list[int]:
        self._check()
        return fake_chat.chat_begin(self)

    def think_prefix(self, prefix: Sequence[int], mode: int) -> list[int]:
        self._check()
        return fake_chat.think_prefix(self, prefix, mode)

    def render_message(self, prefix: Sequence[int], role: str, content: str) -> list[int]:
        self._check()
        return fake_chat.render_message(self, prefix, role, content)

    def assistant_prefix(self, prefix: Sequence[int], mode: int) -> list[int]:
        self._check()
        return fake_chat.assistant_prefix(self, prefix, mode)

    def qwen_reasoning_effort(self, mode: int) -> str | None:
        self._check()
        return fake_chat.qwen_reasoning_effort(self, mode)

    def encode_vision(self, data: bytes | Path) -> FakeVisionEmbedding:
        self._check()
        if not self._info.has_vision:
            raise VisionUnsupported("this engine has no vision encoder")
        if isinstance(data, Path):
            data = data.read_bytes()
        return self._native.encode_vision(data)

    def render_multimodal(
        self,
        prefix: Sequence[int],
        role: str,
        text_parts: Sequence[str],
        data: Sequence[bytes],
    ) -> tuple[list[int], tuple[VisionSpan, ...]]:
        """Compute a pure multimodal render and free the transient embeddings."""
        self._check()
        if not self._info.has_vision:
            raise VisionUnsupported("this engine has no vision encoder")
        embeddings: list[FakeVisionEmbedding] = []
        try:
            for item in data:
                embeddings.append(self.encode_vision(item))
            delta, spans = fake_chat.multimodal_message(self, prefix, role, text_parts, embeddings)
            return list(delta), tuple(spans)
        finally:
            for embedding in embeddings:
                embedding.close()

    def has_vision_encoder(self) -> bool:
        self._check()
        return self._info.has_vision and not any(name in self._native.absent for name in vision.REQUIRED_VISION_SYMBOLS)

    def bind_tp_transport(self) -> None:
        """Fake engines do not create a real transport; record the call."""
        self._check()
        self.tp_bound = True

    def eos(self) -> int:
        self._check()
        return FAKE_EOS

    def is_stop(self, token: int) -> bool:
        self._check()
        return token == FAKE_EOS

    def is_stop_for_think_mode(self, token: int, mode: int) -> bool:
        self._check()
        if self.is_stop(token):
            return True
        if self._info.is_mistral5:
            # ds4 excludes Mistral thinking-control tokens from stop scanning.
            return False
        enabled = mode in (1, 2, 3, 4) or 1001 <= mode <= 1100
        return not enabled and token in (
            fake_chat.SPECIAL_TOKENS["<think>"],
            fake_chat.SPECIAL_TOKENS["</think>"],
        )

    def create_session(self, ctx: int) -> FakeSession:
        self._check()
        session = FakeSession(self, ctx)
        self._sessions.add(session)
        return session

    def close(self) -> None:
        self._assert_thread()
        for session in list(self._sessions):
            session.close()
        self.raw = 0


class FakeStagedPayload:
    def __init__(self, tokens: Sequence[int]) -> None:
        self.tokens = list(tokens)
        self.bytes = PAYLOAD_STRIDE * len(self.tokens)
        self._data = encode_payload(self.tokens)
        self.closed = False

    def write(self, file: BinaryIO) -> None:
        if self.closed:
            raise EngineError("staged payload is closed")
        file.write(self._data)
        file.flush()

    def close(self) -> None:
        self.closed = True


class FakeSnapshot:
    def __init__(self, tokens: Sequence[int], prompt_length: int) -> None:
        self.tokens = list(tokens)
        self.prompt_length = prompt_length
        self.nbytes = 1024 * len(tokens)
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeVisionEmbedding:
    """Owning fake embedding mirroring the native transfer/close contract."""

    def __init__(  # noqa: PLR0913 - The fake mirror carries the native embedding metadata.
        self,
        native: FakeNative,
        token: int,
        *,
        fingerprint: bytes,
        token_count: int,
        layout: int,
        grid_width: int,
        grid_height: int,
        width: int,
        height: int,
        content_width: int,
        content_height: int,
    ) -> None:
        self._native, self._token, self._owned = native, token, True
        self.fingerprint = fingerprint
        self.token_count = token_count
        self.layout = layout
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.width = width
        self.height = height
        self.content_width = content_width
        self.content_height = content_height

    def transfer(self) -> None:
        if not self._owned:
            raise EngineError("fake vision embedding is already owned by a session span")
        self._owned = False

    def close(self) -> None:
        if self._owned:
            self._owned = False
            self._native._free_vision(self._token)

    def free(self) -> None:
        """Free the retained buffer regardless of transfer state (pool use)."""
        if self._token in self._native._vision_live:
            self._native._free_vision(self._token)
        self._owned = False


class FakeSession(_Handle):
    def __init__(self, engine: FakeEngine, ctx: int) -> None:
        super().__init__()
        self._engine, self._native, self._ctx = engine, engine._native, ctx
        self._tokens: list[int] = []
        self._logits: list[float] | None = None
        self.logit_copies = self.logit_sets = 0
        self._prompt_length = 0
        self._valid = False
        self._vision_pool: list[FakeVisionEmbedding] = []
        self._vision_spans: list[VisionSpan] = []
        self._vision_synced = False
        self.calls: list[tuple[Any, ...]] = []
        self.samples: list[tuple[float, int, float, float]] = []

    def sync(
        self,
        tokens: Sequence[int],
        *,
        progress: ProgressFn | None = None,
        cancel: CancelFn | None = None,
    ) -> SyncStatus:
        status = self._sync_impl(tokens, "sync", progress=progress, cancel=cancel)
        # Native text sync stores zero image identities, clearing image state.
        self._vision_synced = False
        return status

    def sync_multimodal(
        self,
        tokens: Sequence[int],
        *,
        progress: ProgressFn | None = None,
        cancel: CancelFn | None = None,
    ) -> SyncStatus:
        status = self._sync_impl(tokens, "sync_multimodal", progress=progress, cancel=cancel)
        self._vision_synced = bool(self._vision_spans)
        return status

    def _sync_impl(
        self,
        tokens: Sequence[int],
        label: str,
        *,
        progress: ProgressFn | None,
        cancel: CancelFn | None,
    ) -> SyncStatus:
        self._check()
        if self._native.sync_fail > 0:
            self._native.sync_fail -= 1
            raise EngineError("sync rejected")
        self._logits = None
        if not tokens:
            raise EmptyPromptError("prompt must be nonempty and shorter than context")
        if len(tokens) >= self._ctx:
            raise EngineError("prompt must be nonempty and shorter than context")
        target = list(tokens)
        start = len(self._tokens)
        if not self._valid or target[:start] != self._tokens:
            self._tokens = []
            start = 0
        self._valid = True
        status = SyncStatus.DONE
        if progress:
            progress("prefill_chunk", start, len(target))
        while len(self._tokens) < len(target):
            if cancel and cancel():
                status = SyncStatus.INTERRUPTED
                break
            end = min(len(self._tokens) + self._native.chunk, len(target))
            self._tokens.extend(target[len(self._tokens) : end])
            self._native.clock.advance(self._native.chunk_seconds)
            if progress:
                progress("prefill_chunk", end, len(target))
        self._prompt_length = len(self._tokens)
        self.calls.append((label, len(self._tokens) - start))
        return status

    def _distribution(self) -> list[float] | None:
        self._check()
        if not self._valid:
            return None
        if self._logits is None:
            token = self._native.script(self._tokens[: self._prompt_length], self._tokens[self._prompt_length :])
            distribution = [0.0] * self._engine.info().vocab_size
            if 0 <= token < len(distribution):
                distribution[token] = 1.0
            self._logits = distribution
        return self._logits

    def copy_logits(self, out: Any) -> None:
        self._check()
        size = self._engine.info().vocab_size
        if len(out) != size:
            raise ValueError(f"logits buffer must equal the vocabulary size ({size})")
        distribution = self._distribution()
        if distribution is None:
            raise EngineError("session checkpoint is invalid; sync first")
        for index, value in enumerate(distribution):
            out[index] = value
        self.logit_copies += 1

    def set_logits(self, values: Sequence[float]) -> None:
        self._check()
        size = self._engine.info().vocab_size
        if len(values) != size:
            raise ValueError(f"logits buffer must equal the vocabulary size ({size})")
        if not self._valid:
            raise EngineError("session checkpoint is invalid; sync first")
        self._logits = [float(value) for value in values]
        self.logit_sets += 1

    def sample(
        self,
        temperature: float,
        top_k: int,
        top_p: float,
        min_p: float,
        rng: C.c_uint64,
    ) -> int:
        self._check()
        if not self._valid:
            return -1
        self.samples.append((temperature, top_k, top_p, min_p))
        # SplitMix64: deterministic state evolution, independent of the script.
        mask = (1 << 64) - 1
        value = (rng.value + 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        rng.value = value ^ (value >> 31)
        distribution = self._distribution()
        if distribution is None:
            return -1
        return max(range(len(distribution)), key=distribution.__getitem__)

    def argmax(self) -> int:
        distribution = self._distribution()
        if distribution is None:
            return -1
        return max(range(len(distribution)), key=distribution.__getitem__)

    def eval(self, token: int) -> None:
        self._check()
        if not self._valid:
            raise EngineError("session checkpoint is invalid")
        if len(self._tokens) >= self._ctx:
            raise EngineError("context is full")
        self._tokens.append(token)
        self._logits = None
        self.calls.append(("eval", token))

    def eval_speculative(
        self,
        first_token: int,
        max_tokens: int,
        eos_token: int,
        sampling: SamplingPolicy,
        rng: Any,
    ) -> list[int]:
        self._check()
        provider = self._native.speculative
        tokens = list(
            provider(
                first_token,
                max_tokens,
                eos_token,
                sampling,
                rng,
            )
            if provider is not None
            else [first_token]
        )
        self._tokens.extend(tokens)
        self._valid = True
        self._logits = None
        self.calls.append(("eval_speculative", first_token, max_tokens, tuple(tokens)))
        return tokens

    def presence_penalty_supported(self) -> bool:
        return {
            "ds4_session_begin_sampling",
            "ds4_session_note_output",
        }.isdisjoint(self._native.absent)

    def begin_sampling(self, presence_penalty: float) -> None:
        self._check()
        if "ds4_session_begin_sampling" in self._native.absent:
            if presence_penalty:
                raise EngineError("presence penalty is not supported by this legacy libds4")
            return
        self.calls.append(("begin_sampling", presence_penalty))

    def note_output(self, token: int) -> None:
        self._check()
        if "ds4_session_note_output" not in self._native.absent:
            self.calls.append(("note_output", token))

    def rewind(self, pos: int) -> None:
        self._check()
        self._prompt_length = min(self._prompt_length, max(pos, 0))
        if pos < len(self._tokens):
            del self._tokens[max(0, pos) :]
            self._valid = False
            self.calls.append(("rewind", pos))
        self._logits = None

    def pos(self) -> int:
        self._check()
        return len(self._tokens)

    def ctx(self) -> int:
        self._check()
        return self._ctx

    def tokens(self) -> list[int]:
        self._check()
        return list(self._tokens)

    def common_prefix(self, tokens: Sequence[int]) -> int:
        self._check()
        if not self._valid:
            return 0
        count = 0
        for live, requested in zip(self._tokens, tokens):
            if live != requested:
                break
            count += 1
        return count

    def checkpoint_valid(self) -> bool:
        self._check()
        return self._valid

    def invalidate(self) -> None:
        self._check()
        self._valid = False
        self._logits = None

    def file_payloads_supported(self) -> bool:
        self._check()
        self._native.payload_support_threads.append(threading.get_ident())
        support = self._native.payload_support
        return True if support is None else support

    def append_multimodal(
        self,
        role: str,
        text_parts: Sequence[str],
        embeddings: Sequence[VisionEmbedding],
        prefix: Sequence[int],
    ) -> tuple[list[int], tuple[VisionSpan, ...]]:
        self._check()
        fake_embeddings = [cast("FakeVisionEmbedding", embedding) for embedding in embeddings]
        delta, spans = fake_chat.multimodal_message(self._engine, prefix, role, text_parts, fake_embeddings)
        for embedding in fake_embeddings:
            embedding.transfer()
        self._vision_pool.extend(fake_embeddings)
        self._vision_spans.extend(spans)
        return list(delta), tuple(spans)

    def register_vision(self, embeddings: Sequence[VisionEmbedding]) -> None:
        """Register already-encoded embeddings into the retained pool."""
        self._check()
        fake_embeddings = [cast("FakeVisionEmbedding", embedding) for embedding in embeddings]
        for embedding in fake_embeddings:
            embedding.transfer()
        self._vision_pool.extend(fake_embeddings)

    def set_vision_spans(self, spans: Sequence[VisionSpan]) -> None:
        self._check()
        self._vision_spans = list(spans)

    def prune_vision_pool(self) -> None:
        """Free pool embeddings no longer referenced by the active span set."""
        self._check()
        active = list(self._vision_spans)
        remaining: dict[bytes, int] = {}
        for span in active:
            remaining[span.fingerprint] = remaining.get(span.fingerprint, 0) + 1
        kept: list[FakeVisionEmbedding] = []
        for embedding in self._vision_pool:
            if remaining.get(embedding.fingerprint, 0) > 0:
                remaining[embedding.fingerprint] -= 1
                kept.append(embedding)
            else:
                embedding.free()
        self._vision_pool = kept

    def clear_vision_spans(self) -> None:
        self._vision_spans.clear()
        self._vision_synced = False
        for embedding in self._vision_pool:
            embedding.free()
        self._vision_pool.clear()

    def has_vision_state(self) -> bool:
        self._check()
        return self._vision_synced

    def payload_bytes(self) -> int:
        self._check()
        return PAYLOAD_STRIDE * len(self._tokens)

    def stage_payload(self) -> FakeStagedPayload:
        self._check()
        if not self._valid:
            raise EngineError("session checkpoint is invalid")
        return FakeStagedPayload(self._tokens)

    def load_payload(self, file: BinaryIO, payload_bytes: int) -> None:
        self._check()
        data = file.read(payload_bytes)
        tokens = decode_payload(data, payload_bytes)
        self._tokens = tokens
        self._prompt_length = len(tokens)
        self._valid = True
        self._logits = None
        self.calls.append(("load_payload", len(tokens)))

    def save_snapshot(self) -> FakeSnapshot:
        self._check()
        if not self._valid:
            raise EngineError("session checkpoint is invalid")
        return FakeSnapshot(self._tokens, self._prompt_length)

    def load_snapshot(self, snap: Snapshot) -> None:
        self._check()
        fake_snap = cast("FakeSnapshot", snap)
        if fake_snap.closed:
            raise EngineError("snapshot is closed")
        self._tokens = list(fake_snap.tokens)
        self._prompt_length = fake_snap.prompt_length
        self._valid = True
        self._logits = None

    def close(self) -> None:
        self._assert_thread()
        self.raw = 0
        self._engine._sessions.discard(self)
        self._vision_spans.clear()
        for embedding in self._vision_pool:
            embedding.free()
        self._vision_pool.clear()
