import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Never

import pytest
from test_probe import doctored

from ds4py._native.bindings import CORE_BINDINGS, all_bindings
from ds4py._native.structs import ABI_PROFILE_V2, PROFILE_REQUIRED_BINDINGS
from ds4py._native.typemap import TYPE_MAP_VERSION
from ds4py.abi import manifest
from ds4py.errors import AbiMismatch


def test_unknown_abi_profile_is_refused(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    m.abi_profile = "unknown"
    with pytest.raises(AbiMismatch, match=r"abi_profile.*ds4py build"):
        manifest.validate(m, lib_sha256=manifest.file_sha256(lib), bindings=CORE_BINDINGS)


@pytest.mark.parametrize("name", sorted(PROFILE_REQUIRED_BINDINGS[ABI_PROFILE_V2]))
def test_v2_requires_each_new_qwen4_symbol(
    make_manifest: Any, tmp_path: Path, upstream_headers: Any, name: str
) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    m.bindings[name].ok = False
    with pytest.raises(AbiMismatch, match=rf"{name}.*required.*ds4py build"):
        manifest.validate(m, lib_sha256=manifest.file_sha256(lib), bindings=CORE_BINDINGS)


def test_manifest_preserves_core_binding_requirements(
    make_manifest: Any, tmp_path: Path, upstream_headers: Any
) -> None:
    _lib, m = make_manifest(tmp_path, upstream_headers)
    assert m.bindings["ds4_engine_open"].required is True
    assert m.bindings["ds4_session_eval_speculative"].required is True


def test_matching_manifest_is_accepted(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    v = manifest.validate(m, lib_sha256=manifest.file_sha256(lib), bindings=CORE_BINDINGS)
    assert v.available == {
        b.name
        for b in CORE_BINDINGS
        if b.name not in {"ds4_engine_is_mellum", "ds4_token_stop_class", "ds4_session_supports_payload"}
    }
    assert v.absent == {"ds4_engine_is_mellum", "ds4_token_stop_class", "ds4_session_supports_payload"}
    assert v.warnings == ()


def test_rebuilt_v1_manifest_accepts_absent_qwen4_symbols(
    make_manifest: Any, tmp_path: Path, fork_headers: Any
) -> None:
    lib, m = make_manifest(tmp_path, fork_headers)
    validation = manifest.validate(m, lib_sha256=manifest.file_sha256(lib), bindings=CORE_BINDINGS)
    assert m.abi_profile == "ds4-v1"
    assert {
        "ds4_engine_is_qwen4_35b",
        "ds4_apply_qwen4_sampling_defaults",
        "ds4_session_begin_sampling",
        "ds4_session_note_output",
    } <= validation.absent
    assert {"ds4_session_eval_speculative", "ds4_engine_mtp_exact_sampling"} <= validation.available


def test_unknown_headers_only_warn(make_manifest: Any, tmp_path: Path, fork_headers: Any) -> None:
    lib, m = make_manifest(tmp_path, fork_headers)
    m.headers["ds4.h"] = "0" * 64
    v = manifest.validate(m, lib_sha256=manifest.file_sha256(lib), bindings=CORE_BINDINGS)
    assert "unknown header ds4.h: 000000000000" in v.warnings


def test_changed_prototype_is_refused(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    m.bindings["ds4_session_eval"].prototype = "int ds4_session_eval(ds4_session *, long, char *, size_t)"
    with pytest.raises(AbiMismatch) as e:
        manifest.validate(
            m,
            lib_sha256=manifest.file_sha256(lib),
            bindings=CORE_BINDINGS,
        )
    msg = str(e.value)
    assert "ds4_session_eval(ds4_session *, long, char *, size_t)" in msg
    assert "ds4_session_eval(ds4_session *, int, char *, size_t)" in msg
    assert "ds4py build" in msg


def test_moved_field_is_refused(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    from ds4py._native.structs import StructLayout

    lib, m = make_manifest(tmp_path, upstream_headers)
    layout = m.layouts["ds4_engine_options"]
    fields = dict(layout.fields)
    fields["n_threads"], fields["context_size"] = fields["context_size"], fields["n_threads"]
    m.layouts = dict(m.layouts)
    m.layouts["ds4_engine_options"] = StructLayout(layout.size, fields)
    with pytest.raises(AbiMismatch, match=r"ds4_engine_options\.(n_threads|context_size)"):
        manifest.validate(
            m,
            lib_sha256=manifest.file_sha256(lib),
            bindings=CORE_BINDINGS,
        )


def test_failed_required_probe_is_refused(make_manifest: Any, tmp_path: Path) -> None:
    inc = doctored(
        tmp_path,
        "int ds4_session_eval(ds4_session *s, int token,",
        "int ds4_session_eval(ds4_session *s, long token,",
    )
    lib, m = make_manifest(tmp_path, inc)
    assert not m.bindings["ds4_session_eval"].ok
    with pytest.raises(AbiMismatch, match="ds4_session_eval"):
        manifest.validate(
            m,
            lib_sha256=manifest.file_sha256(lib),
            bindings=CORE_BINDINGS,
        )


def test_library_hash_mismatch_is_refused(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    lib.write_bytes(lib.read_bytes() + b"rebuilt")  # the library changed after its manifest was written
    with pytest.raises(AbiMismatch, match="ds4py build"):
        manifest.validate(
            m,
            lib_sha256=manifest.file_sha256(lib),
            bindings=CORE_BINDINGS,
        )


def test_type_map_version_mismatch_is_refused(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    m = replace(m, type_map_version=TYPE_MAP_VERSION + 1)
    with pytest.raises(AbiMismatch, match="ds4py build"):
        manifest.validate(
            m,
            lib_sha256=manifest.file_sha256(lib),
            bindings=CORE_BINDINGS,
        )


def test_unprobed_extension_binding_is_refused(
    make_manifest: Any, tmp_path: Path, upstream_headers: Any, ext_site: Any
) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)  # probed before the extension was installed
    with pytest.raises(AbiMismatch, match="ds4_engine_layer_count"):
        manifest.validate(
            m,
            lib_sha256=manifest.file_sha256(lib),
            bindings=all_bindings(),
        )


def test_absent_optional_binding_is_listed(
    make_manifest: Any, tmp_path: Path, upstream_headers: Any, ext_site: Any
) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers, bindings=all_bindings())
    v = manifest.validate(
        m,
        lib_sha256=manifest.file_sha256(lib),
        bindings=all_bindings(),
    )
    assert v.absent == {
        "ds4_engine_is_mellum",
        "ds4_token_stop_class",
        "ds4_engine_sampling_defaults",
        "ds4_session_supports_payload",
    }
    assert "ds4_engine_layer_count" in v.available


@pytest.mark.parametrize("records", [{}, None, []])
def test_metal_manifest_requires_shader_records(
    make_manifest: Any, tmp_path: Path, upstream_headers: Any, records: Any
) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    m.backend = "metal"
    m.metal_sources = records
    with pytest.raises(AbiMismatch, match=r"Metal.*ds4py build"):
        manifest.validate(
            m,
            lib_sha256=manifest.file_sha256(lib),
            bindings=CORE_BINDINGS,
        )


def test_manifest_round_trips(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    _lib, m = make_manifest(tmp_path, upstream_headers)
    m.write(tmp_path / "m.json")
    assert manifest.Manifest.read(tmp_path / "m.json") == m


def test_manifest_allows_missing_optional_sections(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    _lib, m = make_manifest(tmp_path, upstream_headers)
    path = tmp_path / "m.json"
    m.write(path)
    data = json.loads(path.read_text())
    del data["live_checks"], data["metal_sources"]
    path.write_text(json.dumps(data))
    assert manifest.Manifest.read(path) == m


@pytest.mark.parametrize(
    ("section", "value"),
    [
        ("headers", []),
        ("headers", {"ds4.h": 123}),
        ("source_commit", 123),
        ("live_checks", {"sync_plans": {}}),
        ("live_checks", {"sync_plans": {"ok": None}}),
    ],
)
def test_malformed_manifest_sections_are_refused(
    make_manifest: Any, tmp_path: Path, upstream_headers: Any, section: str, value: Any
) -> None:
    _lib, m = make_manifest(tmp_path, upstream_headers)
    path = tmp_path / "m.json"
    m.write(path)
    data = json.loads(path.read_text())
    data[section] = value
    path.write_text(json.dumps(data))
    with pytest.raises(TypeError, match="manifest"):
        manifest.Manifest.read(path)


def test_manifest_layout_fields_must_be_a_mapping(make_manifest: Any, tmp_path: Path, upstream_headers: Any) -> None:
    _lib, m = make_manifest(tmp_path, upstream_headers)
    path = tmp_path / "m.json"
    m.write(path)
    data = json.loads(path.read_text())
    data["layouts"]["ds4_engine_options"]["fields"] = None
    path.write_text(json.dumps(data))
    with pytest.raises(TypeError, match="manifest layout fields"):
        manifest.Manifest.read(path)


@pytest.mark.parametrize(
    ("damage", "match"),
    [
        ("missing", "ds4_engine_options"),
        ("size", "ds4_engine_options.*size"),
        ("field", "ds4_engine_options.n_threads"),
    ],
)
def test_incomplete_or_wrong_layout_is_refused(
    make_manifest: Any, tmp_path: Path, upstream_headers: Any, damage: Any, match: Any
) -> None:
    from ds4py._native.structs import StructLayout

    lib, m = make_manifest(tmp_path, upstream_headers)
    m.layouts = dict(m.layouts)
    layout = m.layouts["ds4_engine_options"]
    if damage == "missing":
        del m.layouts["ds4_engine_options"]
    elif damage == "size":
        m.layouts["ds4_engine_options"] = StructLayout(layout.size + 1, layout.fields)
    else:
        fields = dict(layout.fields)
        del fields["n_threads"]
        m.layouts["ds4_engine_options"] = StructLayout(layout.size, fields)
    with pytest.raises(AbiMismatch, match=match):
        manifest.validate(
            m,
            lib_sha256=manifest.file_sha256(lib),
            bindings=CORE_BINDINGS,
        )


def test_failed_atomic_write_preserves_old_manifest(
    make_manifest: Any,
    tmp_path: Path,
    upstream_headers: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    path = tmp_path / "m.json"
    m.write(path)
    previous = path.read_bytes()

    def fail_replace(src: Any, dst: Any) -> Never:
        assert manifest.Manifest.read(src) == m
        assert src.parent == path.parent
        raise OSError("cannot replace")

    monkeypatch.setattr(manifest.os, "replace", fail_replace)
    with pytest.raises(OSError, match="cannot replace"):
        m.write(path)
    assert path.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {lib, path}


@pytest.mark.parametrize("ok", ["false", "true", 1, 0, {"ok": False}, [False], None, ""])
@pytest.mark.parametrize("required", [True, False])
def test_non_boolean_probe_result_is_refused(
    make_manifest: Any, tmp_path: Path, upstream_headers: Any, ok: Any, required: Any
) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    binding = replace(CORE_BINDINGS[0], required=required)
    m.bindings[binding.name].ok = ok
    with pytest.raises(AbiMismatch, match=rf"{binding.name}.*boolean.*ds4py build"):
        manifest.validate(m, lib_sha256=manifest.file_sha256(lib), bindings=[binding])


@pytest.mark.parametrize(("ok", "required"), [(True, True), (False, True), (True, False), (False, False)])
def test_boolean_probe_results_preserve_required_and_optional_semantics(
    make_manifest: Any,
    tmp_path: Path,
    upstream_headers: Any,
    ok: Any,
    required: Any,
) -> None:
    lib, m = make_manifest(tmp_path, upstream_headers)
    binding = replace(CORE_BINDINGS[0], required=required)
    m.bindings[binding.name].ok = ok
    path = tmp_path / "m.json"
    m.write(path)
    m = manifest.Manifest.read(path)
    if required and not ok:
        with pytest.raises(AbiMismatch, match=rf"{binding.name}.*required signature probe failed"):
            manifest.validate(
                m,
                lib_sha256=manifest.file_sha256(lib),
                bindings=[binding],
            )
    else:
        v = manifest.validate(m, lib_sha256=manifest.file_sha256(lib), bindings=[binding])
        assert v.available == ({binding.name} if ok else set())
        assert v.absent == (set() if ok else {binding.name})
