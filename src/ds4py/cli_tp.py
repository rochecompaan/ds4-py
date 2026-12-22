"""Shared tensor-parallel CLI options and the single resolution/validation path.

Raw, stock agent, and Pax all expose the same TP options. Keeping the argument
definitions and the one ``resolve_tp_config`` here prevents the parser surfaces
from drifting and guarantees every entry point builds the same immutable
``TpConfig`` before any native open.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ds4py._native.protocol import TpConfig

if TYPE_CHECKING:
    import argparse

_TP_ROLES = ("leader", "worker")
_TP_TRANSPORTS = ("auto", "rdma", "tcp")


def add_tp_options(parser: argparse.ArgumentParser, *, default_role: str | None = None) -> None:
    """Add the shared leader/worker tensor-parallel options to a parser.

    ``default_role`` fixes the role for a dedicated entry point (for example
    the ``tp-worker`` command always runs as a worker); regular raw/agent/Pax
    parsers leave it unset so the role is chosen explicitly.
    """
    parser.add_argument("--tp-role", dest="tp_role", choices=_TP_ROLES, default=default_role)
    parser.add_argument("--tp-listen-host", dest="tp_listen_host")
    parser.add_argument("--tp-listen-port", dest="tp_listen_port", type=int)
    parser.add_argument("--tp-leader-host", dest="tp_leader_host")
    parser.add_argument("--tp-leader-port", dest="tp_leader_port", type=int)
    parser.add_argument("--tp-transport", dest="tp_transport", choices=_TP_TRANSPORTS)
    parser.add_argument("--tp-rdma-device", dest="tp_rdma_device")
    parser.add_argument("--tp-rdma-gid-index", dest="tp_rdma_gid_index", type=int)
    parser.add_argument("--tp-debug-hash", dest="tp_debug_hash", type=int)


def resolve_tp_config(args: argparse.Namespace) -> TpConfig | None:
    """Validate one parsed namespace and return the immutable config, or None.

    An absent ``--tp-role`` means no tensor parallelism. Every explicit option
    is validated here, so a wrong role/transport/address combination fails
    before the engine opens instead of silently falling back.
    """
    if getattr(args, "tp_role", None) is None:
        return None
    config = TpConfig(
        role=args.tp_role,
        listen_host=args.tp_listen_host,
        listen_port=args.tp_listen_port or 0,
        leader_host=args.tp_leader_host,
        leader_port=args.tp_leader_port or 0,
        transport=args.tp_transport or "tcp",
        rdma_device=args.tp_rdma_device,
        rdma_gid_index=args.tp_rdma_gid_index,
        debug_hash=args.tp_debug_hash or 0,
    )
    config.validate()
    return config
