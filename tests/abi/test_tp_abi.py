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


def test_manifest_unknown_tp_header_warns(cc: str, tmp_path: Path, upstream_headers: Path, make_manifest: Any) -> None:
    from dataclasses import replace

    from ds4py._native.bindings import CORE_BINDINGS, TP_BINDINGS
    from ds4py.abi.manifest import file_sha256, validate

    lib, manifest = make_manifest(tmp_path, upstream_headers, bindings=CORE_BINDINGS)
    manifest = replace(
        manifest,
        tp_headers={"ds4_tp.h": "0" * 64},
        tp_headers_known=False,
        tp_layouts={"ds4_tp_identity": struct_layout(TpIdentity)},
    )
    validation = validate(manifest, lib_sha256=file_sha256(lib), bindings=CORE_BINDINGS, tp_bindings=TP_BINDINGS)
    assert any("tensor-parallel header ds4_tp.h" in w for w in validation.warnings)
    assert not manifest.tp_headers_known


def test_manifest_tp_write_read_roundtrip(cc: str, tmp_path: Path, upstream_headers: Path, make_manifest: Any) -> None:
    from dataclasses import replace

    from ds4py._native.bindings import CORE_BINDINGS, TP_BINDINGS
    from ds4py.abi.manifest import BindingRecord, Manifest, manifest_path

    lib, manifest = make_manifest(tmp_path, upstream_headers, bindings=CORE_BINDINGS)
    tp_hashes = probe.tp_header_hashes(upstream_headers)
    tp_layout = probe.probe_tp_layout(upstream_headers, cc, tmp_path / "tp-layout")
    tp_signatures = probe.probe_tp_signatures(upstream_headers, TP_BINDINGS, cc, tmp_path / "tp-sig")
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
    manifest.write(manifest_path(lib))
    reread = Manifest.read(manifest_path(lib))
    assert reread.tp_headers == manifest.tp_headers
    assert reread.tp_layouts == manifest.tp_layouts
    assert reread.tp_bindings == manifest.tp_bindings


def test_build_manifest_without_tp_header_records_empty_tp_sections(
    tmp_path: Path, fork_headers: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ds4py._native.bindings import CORE_BINDINGS, TP_BINDINGS
    from ds4py._native.loader import LIB_NAME
    from ds4py.abi import build
    from ds4py.abi import probe as probe_mod

    lib = tmp_path / LIB_NAME
    lib.write_bytes(b"dummy")
    monkeypatch.setattr(probe_mod, "probe_abi", lambda *a: ("ds4-v1", {}))
    monkeypatch.setattr(probe_mod, "header_hashes", lambda *a: {"ds4.h": "h", "ds4_kvstore.h": "k"})
    monkeypatch.setattr(probe_mod, "headers_known", lambda *a: True)
    monkeypatch.setattr(probe_mod, "tp_header_hashes", lambda *a: {})
    monkeypatch.setattr(probe_mod, "probe_tp_layout", lambda *a: None)
    monkeypatch.setattr(
        probe_mod,
        "probe_tp_signatures",
        lambda *a: {b.name: probe.ProbeResult(False, "missing ds4_tp.h") for b in TP_BINDINGS},
    )
    from types import SimpleNamespace

    monkeypatch.setattr(build.shutil, "which", lambda *a: "git")
    monkeypatch.setattr(build.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="cafebabe\n"))
    signatures = {b.name: probe.ProbeResult(True, "") for b in CORE_BINDINGS}
    manifest = build._build_manifest(
        fork_headers,
        lib,
        "cpu",
        "cc",
        tmp_path,
        CORE_BINDINGS,
        signatures,
        build.sys.stderr,
        {},
    )
    assert manifest.tp_headers == {}
    assert manifest.tp_layouts == {}
    assert set(manifest.tp_bindings) == {b.name for b in TP_BINDINGS}
    assert all(not record.ok for record in manifest.tp_bindings.values())
