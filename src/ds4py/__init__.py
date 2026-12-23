"""Python interface to ds4."""

from ._native.protocol import ThinkMode, TpConfig
from .engine.logits import CooperativeLogitsHook, LogitsHook, LogitsView
from .engine.session import Engine, Session, open
from .errors import (
    AbiError,
    AbiMismatch,
    BuildError,
    CheckpointError,
    Ds4pyError,
    EngineError,
    EngineLockedError,
    LibraryAlreadyLoaded,
    LibraryNotFound,
    MissingBinding,
    ModelFileError,
    TypeMapError,
    WorkerPoisonedError,
)

__all__ = [
    "AbiError",
    "AbiMismatch",
    "BuildError",
    "CheckpointError",
    "CooperativeLogitsHook",
    "Ds4pyError",
    "Engine",
    "EngineError",
    "EngineLockedError",
    "LibraryAlreadyLoaded",
    "LibraryNotFound",
    "LogitsHook",
    "LogitsView",
    "MissingBinding",
    "ModelFileError",
    "Session",
    "ThinkMode",
    "TpConfig",
    "TypeMapError",
    "WorkerPoisonedError",
    "open",
]
