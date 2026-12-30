"""Family-aware sampling parameters and native-compatible random state."""

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ds4py._native.protocol import EngineInfo
from ds4py._native.protocol import MISTRAL5_MINI_MODEL_ID
from ds4py._native.rng import rng_state


@dataclass(frozen=True)
class SamplingOverrides:
    """Original user values; ``None`` lets the current native mode fill a field."""

    temperature: float | None = None
    top_p: float | None = None
    min_p: float | None = None
    top_k: int | None = None
    presence_penalty: float | None = None
    seed: int | None = None


@dataclass(frozen=True)
class SamplingPolicy:
    temperature: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.05
    top_k: int = 0
    seed: int | None = None
    presence_penalty: float = 0.0

    @classmethod
    def for_engine(  # noqa: PLR0913 - Sampling mirrors all native policy knobs.
        cls,
        info: EngineInfo,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        presence_penalty: float | None = None,
    ) -> SamplingPolicy:
        return cls(
            temperature=1.0 if temperature is None else temperature,
            top_p=(0.95 if info.is_glm_dsa else 1.0) if top_p is None else top_p,
            min_p=(
                (
                    0.0
                    if info.is_glm_dsa
                    else (0.005 if info.is_mistral5 and info.model_id == MISTRAL5_MINI_MODEL_ID else 0.05)
                )
                if min_p is None
                else min_p
            ),
            top_k=0 if top_k is None else top_k,
            seed=seed,
            presence_penalty=0.0 if presence_penalty is None else presence_penalty,
        )


class Rng:
    def __init__(self, seed: int | None) -> None:
        if seed is None or seed == 0:
            seed = int(time.time()) ^ (os.getpid() << 32) ^ time.process_time_ns()
            seed = (seed & ((1 << 64) - 1)) or 1
        self.state = rng_state(seed)
