import fcntl
import io
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_probe import doctored

from ds4py._native.loader import LIB_NAME
from ds4py.abi import build, pins
from ds4py.abi.build import build_library
from ds4py.abi.manifest import Manifest, file_sha256, manifest_path
from ds4py.errors import BuildError


@pytest.fixture
def fake_tree(tmp_path: Path, upstream_headers: Any) -> Any:
    tree = tmp_path / "source"
    shutil.copytree(upstream_headers, tree)
    (tree / "Makefile").write_text("")
    (tree / "ds4.c").write_text("")
    return tree


def test_not_a_ds4_tree(tmp_path: Path) -> None:
    (tmp_path / "Makefile").touch()
    with pytest.raises(BuildError, match=r"not a ds4 source tree: missing ds4.h"):
        build_library(tmp_path, backend="cpu", out_dir=tmp_path / "out")


@pytest.mark.parametrize("missing", ["Makefile", "ds4.h", "ds4_kvstore.h", "ds4.c"])
def test_missing_source_file_is_reported_first(
    fake_tree: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: Any
) -> None:
    (fake_tree / missing).unlink()
    monkeypatch.setenv("CC", str(tmp_path / "no-compiler"))
    with pytest.raises(BuildError, match=f"missing {missing}"):
        build_library(fake_tree, backend="cpu", out_dir=tmp_path / "out")


def test_no_compiler(tmp_path: Path, fake_tree: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CC", str(tmp_path / "no-such-cc"))
    with pytest.raises(BuildError, match="no C compiler"):
        build_library(fake_tree, backend="cpu", out_dir=tmp_path / "out")


def only_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *names: Any) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in names:
        (bin_dir / name).write_text("#!/bin/sh\nexit 0\n")
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.delenv("CC", raising=False)


def test_no_make(tmp_path: Path, fake_tree: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    only_tools(tmp_path, monkeypatch, "cc")
    with pytest.raises(BuildError, match="make not found on PATH"):
        build_library(fake_tree, backend="cpu", out_dir=tmp_path / "out")


def test_rocm_needs_linux_or_hipcc(tmp_path: Path, fake_tree: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    only_tools(tmp_path, monkeypatch, "cc", "make")
    if sys.platform == "darwin":
        with pytest.raises(BuildError, match="backend rocm needs Linux"):
            build_library(fake_tree, backend="rocm", out_dir=tmp_path / "out")
    else:
        with pytest.raises(BuildError, match="backend rocm needs hipcc"):
            build_library(fake_tree, backend="rocm", out_dir=tmp_path / "out")


def test_rocm_build_records_rocm_manifest_backend(
    cc: Any, fake_tree: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ds4py.abi.manifest import Manifest, manifest_path

    seen: dict[str, Any] = {}
    monkeypatch.setattr(build, "_preflight", lambda *a: cc)

    def native_make(farm: Any, backend: Any, *args: Any) -> None:
        seen["backend"] = backend
        (farm / LIB_NAME).write_bytes(b"native library")

    monkeypatch.setattr(build, "_run_make", native_make)
    lib = build_library(fake_tree, backend="rocm", out_dir=tmp_path / "out", cc=cc)
    assert seen["backend"] == "rocm"
    assert Manifest.read(manifest_path(lib)).backend == "rocm"


@pytest.mark.skipif(sys.platform == "darwin", reason="metal builds on macOS")
def test_metal_needs_macos(tmp_path: Path, fake_tree: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    only_tools(tmp_path, monkeypatch, "cc", "make")
    with pytest.raises(BuildError, match="backend metal needs macOS"):
        build_library(fake_tree, backend="metal", out_dir=tmp_path / "out")


def test_changed_argument_type_fails_before_make(cc: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = doctored(
        tmp_path,
        "int ds4_session_eval(ds4_session *s, int token,",
        "int ds4_session_eval(ds4_session *s, long token,",
    )
    (tree / "Makefile").write_text("")
    (tree / "ds4.c").write_text("")
    monkeypatch.setattr(build, "_run_make", lambda *a, **k: pytest.fail("make ran"))
    with pytest.raises(BuildError) as e:
        build_library(tree, backend="cpu", out_dir=tmp_path / "out", cc=cc)
    assert "ds4_session_eval" in str(e.value) and "incompatible" in str(e.value)
    assert not (tmp_path / "out" / LIB_NAME).exists()


def test_unknown_layout_is_a_build_error(cc: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = doctored(
        tmp_path,
        "    int n_threads;\n    int context_size;",
        "    int context_size;\n    int n_threads;",
    )
    (tree / "Makefile").write_text("")
    (tree / "ds4.c").write_text("")
    monkeypatch.setattr(build, "_run_make", lambda *a: None)
    with pytest.raises(BuildError, match="unknown ds4 ABI layout generation"):
        build_library(tree, backend="cpu", out_dir=tmp_path / "out", cc=cc)


def test_one_build_per_out_dir(cc: Any, tmp_path: Path, fake_tree: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    out.mkdir()
    held = os.open(out / ".build.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        monkeypatch.setattr(build, "_run_make", lambda *a, **k: pytest.fail("make ran"))
        with pytest.raises(BuildError, match="another ds4py build is using"):
            build_library(fake_tree, backend="cpu", out_dir=out, cc=cc)
    finally:
        os.close(held)


def installed(out: Any) -> Any:
    lib = out / LIB_NAME
    return lib.read_bytes(), Manifest.read(manifest_path(lib)).library_sha256 == file_sha256(lib)


def test_install_switches_the_library_and_manifest_together(
    make_manifest: Any,
    tmp_path: Path,
    upstream_headers: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def pair(name: Any, **changes: Any) -> Any:
        (tmp_path / name).mkdir()
        lib, m = make_manifest(tmp_path / name, upstream_headers)
        lib.write_bytes(name.encode())
        return lib, replace(m, library_sha256=file_sha256(lib), **changes)

    out = tmp_path / "out"
    one, two, four = pair("one"), pair("two"), pair("four")
    three = pair("three", type_map_version=0)
    assert build.install(one[0], one[1], out) == out / LIB_NAME and installed(out) == (
        b"one",
        True,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            Manifest,
            "write",
            lambda self, path: (_ for _ in ()).throw(OSError("disk full")),
        )
        with pytest.raises(OSError, match="disk full"):
            build.install(two[0], two[1], out)
    with pytest.raises(BuildError):
        build.install(three[0], three[1], out)
    assert installed(out) == (b"one", True)
    build.install(four[0], four[1], out)
    assert installed(out) == (b"four", True)
    assert len(list((out / "installs").iterdir())) == 2


@pytest.mark.parametrize("failure", ["missing_root", "changed_shader", "copy", "switch"])
def test_shader_publication_failure_keeps_old_generation(
    make_manifest: Any,
    tmp_path: Path,
    upstream_headers: Any,
    monkeypatch: pytest.MonkeyPatch,
    failure: Any,
) -> None:
    import hashlib

    source = tmp_path / "source"
    (source / "metal").mkdir(parents=True)
    (source / "metal/dense.metal").write_bytes(b"original shader")
    lib, m = make_manifest(source, upstream_headers)
    m.backend = "metal"
    m.metal_sources = {"metal/dense.metal": hashlib.sha256(b"original shader").hexdigest()}
    out = tmp_path / "out"
    current = build.install(lib, m, out, metal_root=source)
    old = current.resolve()
    if failure == "changed_shader":
        (source / "metal/dense.metal").write_bytes(b"wrong shader")
    if failure == "copy":
        original_copy = shutil.copy2

        def fail_copy(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
            if Path(src).suffix == ".metal":
                raise OSError("shader copy failed")
            return original_copy(src, dst, *args, **kwargs)

        monkeypatch.setattr(shutil, "copy2", fail_copy)
    if failure == "switch":
        original_replace = os.replace

        def fail_replace(src: Any, dst: Any) -> Any:
            if Path(dst) == current:
                raise OSError("switch failed")
            return original_replace(src, dst)

        monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises((BuildError, OSError)):
        build.install(lib, m, out, metal_root=None if failure == "missing_root" else source)
    assert current.resolve() == old
    assert (old.parent / "metal/dense.metal").read_bytes() == b"original shader"
    assert len(list((out / "installs").iterdir())) == 1
    assert not (out / f".{LIB_NAME}.new").is_symlink()


def test_metal_build_captures_assets_before_make_and_loads_after_relocation(
    cc: Any,
    fake_tree: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    from unittest.mock import MagicMock

    from ds4py._native import loader

    (fake_tree / "metal").mkdir()
    (fake_tree / "metal/dense.metal").write_bytes(b"captured shader")
    monkeypatch.setattr(build, "_preflight", lambda *a: cc)

    def native_make(farm: Any, *args: Any) -> None:
        (farm / LIB_NAME).write_bytes(b"native library")
        (fake_tree / "metal/dense.metal").write_bytes(b"changed during build")

    monkeypatch.setattr(build, "_run_make", native_make)
    lib = build_library(fake_tree, backend="metal", out_dir=tmp_path / "out", cc=cc)
    m = Manifest.read(manifest_path(lib))
    assert m.metal_sources == {"metal/dense.metal": hashlib.sha256(b"captured shader").hexdigest()}
    shutil.rmtree(fake_tree)
    moved = tmp_path / "moved"
    lib.parent.rename(moved)
    monkeypatch.setattr(loader, "_loaded", None)
    opened = []
    monkeypatch.setattr(loader, "_dlopen", lambda p: opened.append(p) or MagicMock())
    loaded = loader.load_library(moved / LIB_NAME)
    assert opened == [loaded.path]
    assert loaded.path.is_relative_to(moved)
    assert (loaded.path.parent / "metal/dense.metal").read_bytes() == b"captured shader"


def test_mirror_skips_git_and_objects(tmp_path: Path) -> None:
    src, farm = tmp_path / "src", tmp_path / "farm"
    for rel in (
        ".git/HEAD",
        "ds4.c",
        "metal/ds4.metal",
        "ds4.o",
        "metal/ds4.o",
        "libds4.a",
        "libds4.so",
        "libds4.dylib",
    ):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(rel)
    build._mirror(src, farm)
    build._mirror(src, farm)
    files = {str(Path(d, f).relative_to(farm)) for d, _, fs in os.walk(farm) for f in fs}
    assert files == {"ds4.c", "metal/ds4.metal"} and not (farm / ".git").exists()
    assert all((farm / f).is_symlink() and (farm / f).resolve() == (src / f).resolve() for f in files)
    assert not (farm / "metal").is_symlink()


@pytest.mark.parametrize("entry", ["entry", "nested/entry"])
def test_mirror_file_to_directory_preserves_source(tmp_path: Path, entry: Any) -> None:
    src, farm = tmp_path / "src", tmp_path / "farm"
    source_entry = src / entry
    source_entry.parent.mkdir(parents=True)
    source_entry.write_text("original file")
    build._mirror(src, farm)

    source_entry.unlink()
    source_entry.mkdir()
    child = source_entry / "child.c"
    child.write_text("source contents")
    build._mirror(src, farm)
    build._mirror(src, farm)

    assert not child.is_symlink()
    assert child.read_text() == "source contents"
    mirrored = farm / entry
    assert mirrored.is_dir() and not mirrored.is_symlink()
    assert (mirrored / "child.c").is_symlink()
    assert (mirrored / "child.c").resolve() == child.resolve()


def test_mirror_directory_to_file_preserves_source(tmp_path: Path) -> None:
    src, farm = tmp_path / "src", tmp_path / "farm"
    source_entry = src / "entry"
    source_entry.mkdir(parents=True)
    child = source_entry / "child.c"
    child.write_text("source contents")
    build._mirror(src, farm)
    child.unlink()
    source_entry.rmdir()
    source_entry.write_text("replacement file")

    build._mirror(src, farm)
    build._mirror(src, farm)

    assert not source_entry.is_symlink()
    assert source_entry.read_text() == "replacement file"
    assert (farm / "entry").is_symlink()
    assert (farm / "entry").resolve() == source_entry.resolve()


def test_mirror_does_not_recurse_into_itself(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "ds4.c").write_text("source")
    farm = src / "farm"
    build._mirror(src, farm)
    build._mirror(src, farm)
    assert (farm / "ds4.c").read_text() == "source"
    assert not (farm / "farm").exists()


def test_failed_switch_keeps_old_pair_and_cleans_staging(
    make_manifest: Any,
    tmp_path: Path,
    upstream_headers: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    pair = make_manifest(src, upstream_headers)
    out = tmp_path / "out"
    current = build.install(pair[0], pair[1], out)
    held = current.resolve()
    # A killed build may leave its unpublished symlink at this fixed name.
    temporary = out / f".{LIB_NAME}.new"
    temporary.symlink_to("missing-generation")
    original_replace = os.replace

    def fail_switch(source: Any, target: Any) -> Any:
        if Path(target) == current:
            raise OSError("switch failed")
        return original_replace(source, target)

    monkeypatch.setattr(os, "replace", fail_switch)
    with pytest.raises(OSError, match="switch failed"):
        build.install(pair[0], pair[1], out)
    assert current.resolve() == held and installed(out)[1]
    assert not temporary.is_symlink()
    assert len(list((out / "installs").iterdir())) == 1


@pytest.mark.parametrize("after_switch", [False, True])
@pytest.mark.parametrize("relative_out", [False, True])
def test_interrupted_switch_retains_every_published_pair(
    make_manifest: Any,
    tmp_path: Path,
    upstream_headers: Any,
    monkeypatch: pytest.MonkeyPatch,
    after_switch: Any,
    relative_out: Any,
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    pair = make_manifest(src, upstream_headers)
    monkeypatch.chdir(tmp_path)
    out = Path("out") if relative_out else tmp_path / "out"
    current = build.install(pair[0], pair[1], out)
    held = current.resolve()  # A reader may already have resolved the old generation.
    old_bytes = held.read_bytes()
    original_replace = os.replace
    interruption = KeyboardInterrupt("install interrupted")

    def interrupt_switch(source: Any, target: Any) -> Any:
        if Path(target) == current:
            if after_switch:
                original_replace(source, target)
            raise interruption
        return original_replace(source, target)

    monkeypatch.setattr(os, "replace", interrupt_switch)
    with pytest.raises(KeyboardInterrupt) as error:
        build.install(pair[0], pair[1], out)
    assert error.value is interruption
    assert installed(out) == (b"dummy library", True)
    assert held.read_bytes() == old_bytes
    assert Manifest.read(manifest_path(held)).library_sha256 == file_sha256(held)
    assert (current.resolve() != held) is after_switch
    assert len(list((out / "installs").iterdir())) == (2 if after_switch else 1)
    assert not (out / f".{LIB_NAME}.new").is_symlink()


def test_make_failure_streams_output_and_reports_tail(tmp_path: Path) -> None:
    (tmp_path / "Makefile.lib").write_text(
        "libds4:\n\t@i=0; while [ $$i -lt 45 ]; do echo line$$i; i=$$((i+1)); done; exit 1\n"
    )
    log = io.StringIO()
    with pytest.raises(BuildError) as error:
        build._run_make(tmp_path, "cpu", "cc", 1, log)
    assert "line0\n" in log.getvalue() and "line44\n" in log.getvalue()
    assert "line0\n" not in str(error.value) and "line44\n" in str(error.value)


def test_cli_build_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from ds4py.cli import main

    assert main(["build", "--src", str(tmp_path)]) == 1
    assert "ds4py:" in capsys.readouterr().err


@pytest.mark.build
def test_cpu_build_of_upstream(built_upstream: Any, capsys: pytest.CaptureFixture[str]) -> None:
    from ds4py.cli import main

    lib, m = built_upstream
    assert lib.name == LIB_NAME and m.library_sha256 == file_sha256(lib)
    optional = {"ds4_engine_is_mellum", "ds4_session_supports_payload"}
    assert all(r.ok for name, r in m.bindings.items() if name not in optional)
    assert all(not m.bindings[name].ok for name in optional)
    assert m.headers_known and m.backend == "cpu"
    if (Path(os.environ["DS4_SRC_UPSTREAM"]) / ".git").exists():
        assert m.source_commit == pins.UPSTREAM.commit
    # The CLI rebuild shares the farm: objects survive and are not recompiled.
    objects = {p: p.stat().st_mtime_ns for p in (lib.parent / "build").rglob("*.o")}
    held = lib.resolve()
    assert objects
    assert (
        main(
            [
                "build",
                "--src",
                m.source_path,
                "--backend",
                "cpu",
                "--out",
                str(lib.parent),
                "-j",
                "1",
            ]
        )
        == 0
    )
    assert str(lib) in capsys.readouterr().out.splitlines()
    assert all(p.stat().st_mtime_ns == timestamp for p, timestamp in objects.items())
    assert lib.resolve() != held and held.exists()
    assert Manifest.read(manifest_path(lib)).library_sha256 == file_sha256(lib)


@pytest.mark.build
def test_cpu_build_of_fork_with_extension(built_fork: Any) -> None:
    _, m = built_fork
    assert m.headers_known and m.bindings["ds4_engine_sampling_defaults"].ok
