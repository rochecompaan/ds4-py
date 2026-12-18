import importlib
import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from importlib.metadata import MetadataPathFinder
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from ds4py._native.bindings import Binding
    from ds4py.abi.manifest import Manifest


@pytest.fixture(autouse=True)
def isolated_ds4py_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep implicit session and system-prefix writes inside each test."""
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "ds4py-home"))


@pytest.fixture(scope="session")
def built_upstream(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Manifest]:
    from ds4py.abi.build import build_library
    from ds4py.abi.manifest import Manifest, manifest_path

    src = os.environ.get("DS4_SRC_UPSTREAM")
    if src is None or src == "":
        pytest.skip("DS4_SRC_UPSTREAM is not set")
    lib = build_library(Path(src), backend="cpu", out_dir=tmp_path_factory.mktemp("upstream-build"))
    return lib, Manifest.read(manifest_path(lib))


@pytest.fixture(scope="session")
def built_fork(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Manifest]:
    from ds4py.abi.build import build_library
    from ds4py.abi.manifest import Manifest, manifest_path

    src = os.environ.get("DS4_SRC_FORK")
    if src is None or src == "":
        pytest.skip("DS4_SRC_FORK is not set")
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str((Path(__file__).parent / "fixtures" / "ext_site").resolve()))
        importlib.invalidate_caches()
        MetadataPathFinder().invalidate_caches()
        try:
            lib = build_library(Path(src), backend="cpu", out_dir=tmp_path_factory.mktemp("fork-build"))
            return lib, Manifest.read(manifest_path(lib))
        finally:
            MetadataPathFinder().invalidate_caches()


@pytest.fixture
def cc() -> str:
    compiler = os.environ.get("CC") or shutil.which("cc")
    if compiler is None or compiler == "":
        pytest.skip("C compiler not available")
    return compiler


@pytest.fixture
def ext_site(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    site = Path(__file__).parent / "fixtures" / "ext_site"
    monkeypatch.syspath_prepend(str(site.resolve()))
    importlib.invalidate_caches()
    MetadataPathFinder().invalidate_caches()
    yield site
    MetadataPathFinder().invalidate_caches()


@pytest.fixture
def upstream_headers() -> Path:
    return Path(__file__).parent / "fixtures" / "ds4-headers" / "upstream"


@pytest.fixture
def fork_headers() -> Path:
    return Path(__file__).parent / "fixtures" / "ds4-headers" / "fork"


@pytest.fixture(scope="session")
def probed() -> dict[Any, Any]:
    return {}


@pytest.fixture
def make_manifest(
    cc: str,
    probed: dict[Any, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., tuple[Path, Manifest]]:
    from ds4py._native.bindings import CORE_BINDINGS
    from ds4py._native.loader import LIB_NAME
    from ds4py._native.typemap import TYPE_MAP_VERSION
    from ds4py.abi import probe
    from ds4py.abi.manifest import BindingRecord, Manifest, file_sha256

    def make(
        where: Path,
        headers_dir: Path,
        bindings: Sequence[Binding] = CORE_BINDINGS,
    ) -> tuple[Path, Manifest]:
        lib = where / LIB_NAME
        lib.write_bytes(b"dummy library")
        key = (headers_dir.resolve(), tuple(b.name for b in bindings))
        if key not in probed:
            work = tmp_path_factory.mktemp("probe")
            probed[key] = (
                probe.probe_signatures(headers_dir, bindings, cc, work / "signatures"),
                probe.probe_abi(headers_dir, cc, work / "layouts"),
            )
        signatures, (abi_profile, layouts) = probed[key]
        hashes = probe.header_hashes(headers_dir)
        from ds4py._native.structs import PROFILE_REQUIRED_BINDINGS

        return lib, Manifest(
            type_map_version=TYPE_MAP_VERSION,
            abi_profile=abi_profile,
            library_file=LIB_NAME,
            library_sha256=file_sha256(lib),
            source_path=str(headers_dir),
            source_commit=None,
            backend="cpu",
            headers=hashes,
            headers_known=probe.headers_known(hashes),
            bindings={
                b.name: BindingRecord(
                    b.normalized,
                    b.required or b.name in PROFILE_REQUIRED_BINDINGS[abi_profile],
                    b.source,
                    signatures[b.name].ok,
                    signatures[b.name].message,
                )
                for b in bindings
            },
            layouts=layouts,
        )

    return make


@pytest.fixture
def fresh_loader() -> Iterator[None]:
    from ds4py._native import loader

    loader._loaded = None
    yield
    loader._loaded = None


@pytest.fixture(scope="session")
def live_lib() -> Path:
    from ds4py._native.loader import resolve_lib_path

    if os.environ.get("DS4_TEST_MODEL") in (None, ""):
        pytest.skip("DS4_TEST_MODEL is not set")
    lib = resolve_lib_path(None)
    if not lib.is_file():
        pytest.skip(f"library not found: {lib}")
    return lib
