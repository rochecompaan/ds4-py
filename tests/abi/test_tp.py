"""TP-only ABI probe: optional ds4_tp.h fingerprint and ds4_tp_identity layout."""

from pathlib import Path
from typing import Any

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


def test_manifest_records_and_validates_tp_probe(
    cc: str, tmp_path: Path, upstream_headers: Path, make_manifest: Any
) -> None:
    from dataclasses import replace

    from ds4py._native.bindings import CORE_BINDINGS, TP_BINDINGS
    from ds4py._native.structs import struct_layout
    from ds4py.abi.manifest import BindingRecord, file_sha256, validate

    lib, manifest = make_manifest(tmp_path, upstream_headers, bindings=CORE_BINDINGS)
    tp_hashes = probe.tp_header_hashes(upstream_headers)
    tp_layout = probe.probe_tp_layout(upstream_headers, cc, tmp_path / "tp-layout")
    tp_signatures = probe.probe_tp_signatures(upstream_headers, TP_BINDINGS, cc, tmp_path / "tp-sig")
    assert tp_hashes and tp_layout is not None
    manifest = replace(
        manifest,
        tp_headers=tp_hashes,
        tp_layouts={"ds4_tp_identity": tp_layout},
        tp_bindings={
            b.name: BindingRecord(
                b.normalized, False, b.source, tp_signatures[b.name].ok, tp_signatures[b.name].message
            )
            for b in TP_BINDINGS
        },
    )
    validation = validate(
        manifest,
        lib_sha256=file_sha256(lib),
        bindings=CORE_BINDINGS,
        tp_bindings=TP_BINDINGS,
    )
    assert {b.name for b in TP_BINDINGS} <= validation.available
    # The recorded layout must match the mirrored ds4_tp_identity.
    assert manifest.tp_layouts["ds4_tp_identity"] == struct_layout(TpIdentity)


def test_manifest_without_tp_header_validates_as_absent(tmp_path: Path, fork_headers: Path, make_manifest: Any) -> None:
    from ds4py._native.bindings import CORE_BINDINGS, TP_BINDINGS
    from ds4py.abi.manifest import file_sha256, validate

    lib, manifest = make_manifest(tmp_path, fork_headers, bindings=CORE_BINDINGS)
    validation = validate(manifest, lib_sha256=file_sha256(lib), bindings=CORE_BINDINGS, tp_bindings=TP_BINDINGS)
    assert {b.name for b in TP_BINDINGS} <= validation.absent
