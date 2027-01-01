"""Python-owned values and opaque native handle contracts."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol

if TYPE_CHECKING:
    import ctypes

    from ds4py.engine.sampling import SamplingPolicy


class ThinkMode(IntEnum):
    NONE = 0
    HIGH = 1
    MAX = 2
    LOW = 3
    MEDIUM = 4


class StopClass(IntEnum):
    NONE = 0
    EOS = 1
    EOS_ALT = 2
    PROTOCOL = 3
    MARKER = 4


THINK_LEVEL_BASE = 1000
BACKENDS = {"metal": 0, "cuda": 1, "rocm": 1, "cpu": 2}


def validate_ssd_streaming(enabled: object, cache_bytes: object) -> None:
    if not isinstance(enabled, bool):
        raise TypeError("SSD streaming must be a bool")
    if cache_bytes is None:
        if enabled:
            raise ValueError("SSD streaming requires a cache byte budget (--ssd-streaming-cache-bytes)")
        return
    if not enabled:
        raise ValueError("a cache byte budget requires SSD streaming (--ssd-streaming)")
    if type(cache_bytes) is not int:
        raise TypeError("SSD streaming cache bytes must be a positive uint64")
    if not 0 < cache_bytes < 1 << 64:
        raise ValueError("SSD streaming cache bytes must be a positive uint64")


@dataclass(frozen=True)
class EngineConfig:
    model: Path
    ctx: int = 100_000
    backend: str = "cpu"
    threads: int = 0
    mtp_path: Path | None = None
    mtp_draft_tokens: int = 1
    mtp: bool = False
    ssd_streaming: bool = False
    ssd_streaming_cache_bytes: int | None = None

    def __post_init__(self) -> None:
        validate_ssd_streaming(self.ssd_streaming, self.ssd_streaming_cache_bytes)
        object.__setattr__(self, "model", Path(self.model).absolute())
        if self.mtp_path is not None:
            object.__setattr__(self, "mtp_path", Path(self.mtp_path).absolute())


@dataclass(frozen=True)
class SamplingOptionsInput:
    """Plain scalar/flag values exchanged with the native sampling helper."""

    temperature: float = 0.0
    top_p: float = 0.0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    top_k: int = 0
    temperature_set: bool = False
    top_p_set: bool = False
    min_p_set: bool = False
    presence_penalty_set: bool = False
    top_k_set: bool = False


@dataclass(frozen=True)
class LibraryIdentity:
    """Stable source and binary identity of one validated native library."""

    source_commit: str | None
    library_sha256: str


@dataclass(frozen=True)
class EngineInfo:
    name: str
    model_id: int
    family: str
    is_deepseek41: bool
    is_glm_dsa: bool
    is_qwen4: bool
    has_vision: bool
    routed_quant_bits: int
    mtp_draft_tokens: int
    vocab_size: int
    is_mellum: bool = False
    is_qwen4_35b: bool = False
    mtp_exact_sampling: bool = False
    has_speculative: bool = False
    has_qwen4_sampling_defaults: bool = False


def family_of(*, deepseek41: bool, glm: bool, qwen: bool, mellum: bool = False) -> str:
    if mellum:
        return "hermes"
    return "deepseek41" if deepseek41 else "glm" if glm else "qwen" if qwen else "deepseek4"


class SyncStatus(Enum):
    DONE = auto()
    INTERRUPTED = auto()


ProgressFn = Callable[[str, int, int], None]
CancelFn = Callable[[], bool]


class Snapshot(Protocol):
    nbytes: int

    def close(self) -> None: ...


class StagedPayload(Protocol):
    bytes: int  # declared size of the staged payload

    def write(self, file: BinaryIO) -> None: ...
    def close(self) -> None: ...


class SessionHandle(Protocol):
    raw: int  # session pointer, for extensions

    def sync(
        self,
        tokens: Sequence[int],
        *,
        progress: ProgressFn | None = None,
        cancel: CancelFn | None = None,
    ) -> SyncStatus: ...
    def sample(
        self,
        temperature: float,
        top_k: int,
        top_p: float,
        min_p: float,
        rng: ctypes.c_uint64,
    ) -> int: ...
    def argmax(self) -> int: ...
    def copy_logits(self, out: Any) -> None: ...
    def set_logits(self, values: Sequence[float]) -> None: ...
    def eval(self, token: int) -> None: ...
    def eval_speculative(
        self,
        first_token: int,
        max_tokens: int,
        eos_token: int,
        sampling: SamplingPolicy,
        rng: ctypes.c_uint64,
    ) -> list[int]: ...
    def presence_penalty_supported(self) -> bool: ...
    def begin_sampling(self, presence_penalty: float) -> None: ...
    def note_output(self, token: int) -> None: ...
    def rewind(self, pos: int) -> None: ...
    def pos(self) -> int: ...
    def ctx(self) -> int: ...
    def tokens(self) -> list[int]: ...
    def common_prefix(self, tokens: Sequence[int]) -> int: ...
    def checkpoint_valid(self) -> bool: ...
    def invalidate(self) -> None: ...
    def file_payloads_supported(self) -> bool: ...
    def payload_bytes(self) -> int: ...
    def stage_payload(self) -> StagedPayload: ...
    def load_payload(self, file: BinaryIO, payload_bytes: int) -> None: ...
    def save_snapshot(self) -> Snapshot: ...
    def load_snapshot(self, snap: Snapshot) -> None: ...
    def close(self) -> None: ...


class EngineHandle(Protocol):
    raw: int  # engine pointer, for extensions

    def info(self) -> EngineInfo: ...
    def tokenize(self, text: str, *, rendered: bool = False) -> list[int]: ...
    def chat_begin(self) -> list[int]: ...
    def think_prefix(self, prefix: Sequence[int], mode: int) -> list[int]: ...
    def render_message(self, prefix: Sequence[int], role: str, content: str) -> list[int]: ...
    def assistant_prefix(self, prefix: Sequence[int], mode: int) -> list[int]: ...
    def qwen_reasoning_effort(self, mode: int) -> str | None: ...
    def apply_qwen4_sampling_defaults(self, mode: int, options: SamplingOptionsInput) -> SamplingOptionsInput: ...
    def token_text(self, token: int) -> bytes: ...
    def eos(self) -> int: ...
    def stop_class(self, token: int) -> StopClass: ...
    def is_stop(self, token: int) -> bool: ...
    def is_thinking_control(self, token: int) -> bool: ...
    def is_stop_for_think_mode(self, token: int, mode: int) -> bool: ...
    def create_session(self, ctx: int) -> SessionHandle: ...
    def close(self) -> None: ...


class Native(Protocol):
    backend: str  # the backend the library was built for
    restore_enabled: bool
    library_identity: LibraryIdentity

    def open_engine(self, config: EngineConfig) -> EngineHandle: ...
    def bind(self, name: str) -> Callable[..., Any]: ...
    def parse_think_level(self, text: str) -> int | None: ...
    def think_mode_for_context(self, mode: int, ctx: int) -> int: ...
