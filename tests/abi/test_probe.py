import shutil
from pathlib import Path
from typing import Any

import pytest

from ds4py._native.bindings import CORE_BINDINGS, discover_extension_bindings
from ds4py._native.structs import (
    ABI_PROFILE_V1,
    ABI_PROFILE_V2,
    PROFILE_STRUCTS,
    EngineOptions,
    struct_layout,
)
from ds4py.abi import probe

HEADERS = Path(__file__).parents[1] / "fixtures" / "ds4-headers"


@pytest.fixture
def upstream_headers() -> Path:
    return HEADERS / "upstream"


@pytest.fixture
def fork_headers() -> Path:
    return HEADERS / "fork"


def doctored(tmp_path: Path, old: str, new: str) -> Path:
    include_dir = tmp_path / "include"
    shutil.copytree(HEADERS / "upstream", include_dir)
    header = include_dir / "ds4.h"
    text = header.read_text()
    assert text.count(old) == 1
    header.write_text(text.replace(old, new, 1))
    return include_dir


def test_core_bindings_compile_against_both_pins(
    cc: str, tmp_path: Path, upstream_headers: Path, fork_headers: Path
) -> None:
    for inc in (upstream_headers, fork_headers):
        results = probe.probe_signatures(inc, CORE_BINDINGS, cc, tmp_path / inc.name)
        assert set(results) == {binding.name for binding in CORE_BINDINGS}
        expected_absent = {"ds4_engine_is_mellum"}
        if inc == upstream_headers:
            expected_absent.add("ds4_session_supports_payload")
        else:
            expected_absent.update(
                {
                    "ds4_engine_is_qwen4_35b",
                    "ds4_engine_is_mistral5",
                    "ds4_engine_mistral5_model_id",
                    "ds4_apply_qwen4_sampling_defaults",
                    "ds4_session_begin_sampling",
                    "ds4_session_note_output",
                }
            )
        assert {n for n, r in results.items() if not r.ok} == expected_absent


def test_fork_only_binding_fails_upstream(
    cc: Any, tmp_path: Path, upstream_headers: Any, fork_headers: Any, ext_site: Any
) -> None:
    ext = discover_extension_bindings()
    up = probe.probe_signatures(upstream_headers, ext, cc, tmp_path / "u")
    fk = probe.probe_signatures(fork_headers, ext, cc, tmp_path / "f")
    assert up["ds4_engine_layer_compress_ratio"].ok and fk["ds4_engine_sampling_defaults"].ok
    assert not up["ds4_engine_sampling_defaults"].ok
    assert "ds4_engine_sampling_defaults" in up["ds4_engine_sampling_defaults"].message


def test_changed_argument_type_fails_its_probe(cc: Any, tmp_path: Path) -> None:
    inc = doctored(
        tmp_path,
        "int ds4_session_eval(ds4_session *s, int token,",
        "int ds4_session_eval(ds4_session *s, long token,",
    )
    results = probe.probe_signatures(inc, CORE_BINDINGS, cc, tmp_path / "w")
    assert not results["ds4_session_eval"].ok
    assert "incompatible" in results["ds4_session_eval"].message
    allowed_failures = {
        "ds4_session_eval",
        "ds4_engine_is_mellum",
        "ds4_engine_is_qwen4_35b",
        "ds4_apply_qwen4_sampling_defaults",
        "ds4_session_begin_sampling",
        "ds4_session_note_output",
        "ds4_session_supports_payload",
    }
    assert all(r.ok for n, r in results.items() if n not in allowed_failures)


def test_ctypes_structs_match_the_compiled_layout(
    cc: Any, tmp_path: Path, upstream_headers: Any, fork_headers: Any
) -> None:
    for inc, expected in ((upstream_headers, ABI_PROFILE_V2), (fork_headers, ABI_PROFILE_V1)):
        profile, compiled = probe.probe_abi(inc, cc, tmp_path / inc.name)
        assert profile == expected
        assert compiled == {name: struct_layout(cls) for name, cls in PROFILE_STRUCTS[profile].items()}


def test_moved_field_changes_the_compiled_layout(cc: Any, tmp_path: Path) -> None:
    inc = doctored(
        tmp_path,
        "    int n_threads;\n    int context_size;",
        "    int context_size;\n    int n_threads;",
    )
    compiled = probe.probe_layouts(inc, cc, tmp_path / "w")
    assert compiled["ds4_engine_options"] != struct_layout(EngineOptions)


def test_header_hashes(upstream_headers: Any, fork_headers: Any) -> None:
    assert probe.headers_known(probe.header_hashes(upstream_headers))
    assert probe.headers_known(probe.header_hashes(fork_headers))
    assert not probe.headers_known({"ds4.h": "unrecognized", "ds4_kvstore.h": "unrecognized"})


def test_unknown_layout_is_not_mislabeled_as_v1(cc: str, tmp_path: Path) -> None:
    from ds4py.errors import AbiMismatch

    inc = doctored(tmp_path, "} ds4_sampling_options;", "} ds4_sampling_options_changed;")
    with pytest.raises(AbiMismatch, match="unknown ds4 ABI layout generation"):
        probe.probe_abi(inc, cc, tmp_path / "unknown")


def test_v1_layout_probe_does_not_require_sampling_options(cc: str, tmp_path: Path, fork_headers: Path) -> None:
    profile, layouts = probe.probe_abi(fork_headers, cc, tmp_path / "fork-only")
    assert profile == ABI_PROFILE_V1
    assert "ds4_sampling_options" not in layouts
    assert "ngrams_in_ram" not in layouts["ds4_engine_options"].fields
