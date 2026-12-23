"""Python-owned values and opaque native handle contracts."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol

if TYPE_CHECKING:
    import ctypes

    from ds4py.engine.sampling import SamplingPolicy
    from ds4py.engine.vision import VisionSpan


class VisionEmbedding(Protocol):
    """One owning native/fake image embedding; exactly one owner at a time."""

    def transfer(self) -> object: ...
    def close(self) -> None: ...


class ThinkMode(IntEnum):
    NONE = 0
    HIGH = 1
    MAX = 2
    LOW = 3
    MEDIUM = 4


THINK_LEVEL_BASE = 1000
BACKENDS = {"metal": 0, "cuda": 1, "rocm": 1, "cpu": 2}

# Reviewed upstream ds4_variant numeric IDs (ds4_engine_model_id).
MISTRAL5_NANO_MODEL_ID = 8
MISTRAL5_FLASH_MODEL_ID = 9
MISTRAL5_MINI_MODEL_ID = 10

# Downstream native variants renumbered to 11/12 to avoid colliding with the
# Mistral Nano/Flash IDs 8/9. Family-less v1/v2 records from the old dense
# qwen35 (8) / Bonsai (9) remain readable by the current variants 11/12.
RENUMBERED_DOWNSTREAM_MODEL_IDS = (11, 12)
LEGACY_MODEL_ID_FOR_RENUMBERED = {11: 8, 12: 9}

# ds4_tp_role / ds4_tp_transport numeric values (see ds4_tp.h).
TP_ROLE_NONE = 0
TP_ROLE_LEADER = 1
TP_ROLE_WORKER = 2
TP_TRANSPORT_AUTO = 0
TP_TRANSPORT_RDMA = 1
TP_TRANSPORT_TCP = 2


@dataclass(frozen=True)
class TpConfig:
    """Immutable two-rank tensor-parallel transport configuration."""

    role: str
    listen_host: str | None = None
    listen_port: int = 0
    leader_host: str | None = None
    leader_port: int = 0
    transport: str = "tcp"
    rdma_device: str | None = None
    rdma_gid_index: int | None = None
    debug_hash: int = 0

    def validate(self) -> None:  # noqa: PLR0912 - Flat list of mutually-exclusive option checks.
        """Reject invalid role/transport/address/port/RDMA combinations."""
        if self.role not in ("leader", "worker"):
            raise ValueError(f"tp role must be 'leader' or 'worker', not {self.role!r}")
        if self.transport not in ("auto", "rdma", "tcp"):
            raise ValueError(f"tp transport must be 'auto', 'rdma', or 'tcp', not {self.transport!r}")
        if self.listen_port < 0 or self.leader_port < 0:
            raise ValueError("tp ports must be non-negative")
        if self.role == "leader":
            if self.listen_port <= 0:
                raise ValueError("tp leader requires a positive --tp-listen-port")
            if self.leader_host is not None or self.leader_port != 0:
                raise ValueError("tp leader must not set leader address/port")
        else:
            if self.leader_host is None or self.leader_port <= 0:
                raise ValueError("tp worker requires --tp-leader-host and a positive --tp-leader-port")
            if self.listen_host is not None or self.listen_port != 0:
                raise ValueError("tp worker must not set listen address/port")
        if self.transport == "tcp" and (self.rdma_device is not None or self.rdma_gid_index is not None):
            raise ValueError("tp rdma-device/rdma-gid-index require transport 'rdma' or 'auto'")
        if self.rdma_gid_index is not None and self.rdma_device is None:
            raise ValueError("tp rdma-gid-index requires --tp-rdma-device")
        if self.rdma_gid_index is not None and self.rdma_gid_index < 0:
            raise ValueError("tp rdma-gid-index must be non-negative")
        if self.debug_hash < 0:
            raise ValueError("tp debug-hash must be non-negative")


@dataclass(frozen=True)
class EngineConfig:
    model: Path
    ctx: int = 100_000
    backend: str = "cpu"
    threads: int = 0
    mtp_path: Path | None = None
    mtp_draft_tokens: int = 1
    mtp: bool = False
    vision_path: Path | None = None
    prefill_chunk: int = 0
    ssd_streaming: bool = False
    ssd_streaming_cold: bool = False
    ssd_cache_experts: int = 0
    ssd_cache_bytes: int = 0
    ssd_full_layers: int | None = None
    ssd_preload_experts: int = 0
    tp: TpConfig | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", Path(self.model).absolute())
        if self.mtp_path is not None:
            object.__setattr__(self, "mtp_path", Path(self.mtp_path).absolute())
        if self.vision_path is not None:
            object.__setattr__(self, "vision_path", Path(self.vision_path).absolute())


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
    is_mistral5: bool = False
    mistral5_model_id: str | None = None
    mtp_exact_sampling: bool = False
    has_speculative: bool = False
    has_native_sampling_defaults: bool = False
    has_qwen4_sampling_defaults: bool = False  # Deprecated alias of the shared native sampling helper capability.


def family_of(*, deepseek41: bool, glm: bool, qwen: bool, mellum: bool = False, mistral5: bool = False) -> str:
    if mistral5:
        return "mistral5"
    if mellum:
        return "hermes"
    return "deepseek41" if deepseek41 else "glm" if glm else "qwen" if qwen else "deepseek4"


@dataclass(frozen=True)
class ModelInspection:
    """Family identity reported by the isolated model-inspection child."""

    is_mistral5: bool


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
    def sync_multimodal(
        self,
        tokens: Sequence[int],
        *,
        progress: ProgressFn | None = None,
        cancel: CancelFn | None = None,
    ) -> SyncStatus: ...
    def append_multimodal(
        self,
        role: str,
        text_parts: Sequence[str],
        embeddings: Sequence[VisionEmbedding],
        prefix: Sequence[int],
    ) -> tuple[list[int], tuple[VisionSpan, ...]]: ...
    def register_vision(self, embeddings: Sequence[VisionEmbedding]) -> None: ...
    def set_vision_spans(self, spans: Sequence[VisionSpan]) -> None: ...
    def prune_vision_pool(self) -> None: ...
    def clear_vision_spans(self) -> None: ...
    def has_vision_state(self) -> bool: ...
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
    def apply_native_sampling_defaults(self, mode: int, options: SamplingOptionsInput) -> SamplingOptionsInput: ...
    def apply_qwen4_sampling_defaults(self, mode: int, options: SamplingOptionsInput) -> SamplingOptionsInput: ...
    def token_text(self, token: int) -> bytes: ...
    def eos(self) -> int: ...
    def encode_vision(self, data: bytes | Path) -> VisionEmbedding: ...
    def render_multimodal(
        self,
        prefix: Sequence[int],
        role: str,
        text_parts: Sequence[str],
        data: Sequence[bytes],
    ) -> tuple[list[int], tuple[VisionSpan, ...]]: ...
    def has_vision_encoder(self) -> bool: ...
    def bind_tp_transport(self) -> None: ...
    def is_stop(self, token: int) -> bool: ...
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
