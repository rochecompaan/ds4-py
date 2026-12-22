"""TP-only ABI probe: optional ds4_tp.h fingerprint and ds4_tp_identity layout."""

from pathlib import Path

import pytest

from ds4py._native.structs import TP_STRUCTS, TpIdentity, struct_layout
from ds4py.abi import probe


@pytest.fixture
def upstream_headers() -> Path:
    return Path(__file__).parents[1] / "fixtures" / "ds4-headers" / "upstream"


@pytest.fixture
def fork_headers() -> Path:
    return Path(__file__).parents[1] / "fixtures" / "ds4-headers" / "fork"


def test_tp_header_hash_is_known(upstream_headers: Path) -> None:
    hashes = probe.tp_header_hashes(upstream_headers)
    assert hashes == {"ds4_tp.h": "7308354e355dcbad12d3d2579a782ddc352c5e88fdd5f269306a96b4004695fc"}
    assert probe.tp_headers_known(hashes)


def test_tp_header_absent_from_fork(fork_headers: Path) -> None:
    assert probe.tp_header_hashes(fork_headers) == {}
    assert probe.tp_headers_known(probe.tp_header_hashes(fork_headers))


def test_ds4_tp_identity_layout(cc: str, tmp_path: Path, upstream_headers: Path) -> None:
    layout = probe.probe_tp_layout(upstream_headers, cc, tmp_path / "tp-layout")
    assert layout is not None
    assert layout == struct_layout(TpIdentity)


def test_ds4_tp_identity_is_not_in_the_global_profile(upstream_headers: Path) -> None:
    # ds4_tp_identity must stay a TP-only struct; the global v1/v2 layout probe
    # never references ds4_tp.h, so old FORK sources keep building.
    from ds4py._native.structs import ABI_PROFILE_V1, ABI_PROFILE_V2, PROFILE_STRUCTS

    for profile in (ABI_PROFILE_V1, ABI_PROFILE_V2):
        assert "ds4_tp_identity" not in PROFILE_STRUCTS[profile]
    assert {"ds4_tp_identity": TpIdentity} == TP_STRUCTS


def test_tp_layout_probe_returns_none_without_header(cc: str, tmp_path: Path, fork_headers: Path) -> None:
    assert probe.probe_tp_layout(fork_headers, cc, tmp_path / "tp-none") is None


def test_tp_bindings_compile_only_against_the_tp_header(cc: str, tmp_path: Path, upstream_headers: Path) -> None:
    from ds4py._native.bindings import TP_BINDINGS

    results = probe.probe_tp_signatures(upstream_headers, TP_BINDINGS, cc, tmp_path / "tp-sig")
    assert set(results) == {b.name for b in TP_BINDINGS}
    assert all(result.ok for result in results.values())


def test_tp_bindings_absent_without_header(cc: str, tmp_path: Path, fork_headers: Path) -> None:
    from ds4py._native.bindings import TP_BINDINGS

    results = probe.probe_tp_signatures(fork_headers, TP_BINDINGS, cc, tmp_path / "tp-absent")
    assert not any(result.ok for result in results.values())
