"""Canonical tensor-parallel CLI option resolution shared by raw/stock/Pax."""

import argparse

import pytest

from ds4py._native.protocol import TpConfig
from ds4py.cli_tp import add_tp_options, resolve_tp_config


def parse(argv: list[str], *, default_role: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_tp_options(parser, default_role=default_role)
    return parser.parse_args(argv)


def test_no_role_resolves_to_none() -> None:
    assert resolve_tp_config(parse([])) is None


def test_leader_resolution() -> None:
    args = parse(["--tp-role", "leader", "--tp-listen-port", "7000", "--tp-transport", "tcp"])
    config = resolve_tp_config(args)
    assert config == TpConfig(role="leader", listen_port=7000, transport="tcp")


def test_worker_resolution() -> None:
    args = parse(
        [
            "--tp-role",
            "worker",
            "--tp-leader-host",
            "leader.local",
            "--tp-leader-port",
            "7000",
            "--tp-transport",
            "rdma",
        ]
    )
    config = resolve_tp_config(args)
    assert config == TpConfig(role="worker", leader_host="leader.local", leader_port=7000, transport="rdma")


def test_worker_default_role_for_dedicated_command() -> None:
    args = parse(["--tp-leader-host", "h", "--tp-leader-port", "7000"], default_role="worker")
    config = resolve_tp_config(args)
    assert config is not None and config.role == "worker"


def test_invalid_transport_rejected_by_parser() -> None:
    with pytest.raises(SystemExit):
        parse(["--tp-role", "leader", "--tp-listen-port", "7000", "--tp-transport", "udp"])


def test_invalid_role_rejected_by_parser() -> None:
    with pytest.raises(SystemExit):
        parse(["--tp-role", "coordinator"])


def test_resolve_rejects_leader_without_port() -> None:
    args = argparse.Namespace(
        tp_role="leader",
        tp_listen_host=None,
        tp_listen_port=None,
        tp_leader_host=None,
        tp_leader_port=None,
        tp_transport=None,
        tp_rdma_device=None,
        tp_rdma_gid_index=None,
        tp_debug_hash=None,
    )
    with pytest.raises(ValueError, match="listen-port"):
        resolve_tp_config(args)


@pytest.mark.parametrize(
    "argv",
    [
        ["--tp-listen-host", "0.0.0.0"],
        ["--tp-listen-port", "7000"],
        ["--tp-leader-host", "leader.local"],
        ["--tp-leader-port", "7000"],
        ["--tp-transport", "tcp"],
        ["--tp-rdma-device", "rdma0"],
        ["--tp-rdma-gid-index", "1"],
        ["--tp-debug-hash", "4"],
    ],
)
def test_explicit_tp_option_without_role_is_rejected(argv: list[str]) -> None:
    args = parse(argv)  # no --tp-role
    with pytest.raises(ValueError, match="--tp-role"):
        resolve_tp_config(args)
