"""Persist probe evidence and validate it against installed declarations."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ds4py._json import JsonValue
    from ds4py._native.bindings import Binding
from ds4py._native.structs import (
    PROFILE_REQUIRED_BINDINGS,
    PROFILE_STRUCTS,
    TP_STRUCTS,
    StructLayout,
    struct_layout,
)
from ds4py._native.typemap import TYPE_MAP_VERSION
from ds4py.errors import AbiMismatch

from .pins import KNOWN_HEADERS, KNOWN_TP_HEADERS

MANIFEST_NAME = "libds4.abi.json"
_REBUILD = " Run `ds4py build` to rebuild the library and its manifest. "


def manifest_path(lib: Path) -> Path:
    return lib.resolve().parent / MANIFEST_NAME


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass
class BindingRecord:
    prototype: str
    required: bool
    source: str
    ok: bool
    message: str = ""


def _validate_live_checks(records: object) -> None:
    if not isinstance(records, dict):
        raise TypeError("manifest live_checks must be an object")
    for name, record in records.items():
        if not isinstance(record, dict):
            raise TypeError(f"manifest live check {name} requires boolean ok and string message")
        checked = cast("dict[str, object]", record)
        if (
            "ok" not in checked
            or type(checked["ok"]) is not bool
            or ("message" in checked and not isinstance(checked["message"], str))
        ):
            raise TypeError(f"manifest live check {name} requires boolean ok and string message")


def _require_object_sections(data: dict[str, object], sections: tuple[str, ...]) -> None:
    for section in sections:
        if not isinstance(data.get(section, {}), dict):
            raise TypeError(f"manifest {section} must be an object")


def _require_string_map(data: dict[str, object], sections: tuple[str, ...]) -> None:
    for section in sections:
        for name, value in cast("dict[str, object]", data.get(section, {})).items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise TypeError(f"manifest {section} entries must map strings to strings")


def _require_layouts(data: dict[str, object], section: str, label: str) -> None:
    for name, layout in cast("dict[str, object]", data.get(section, {})).items():
        if not isinstance(layout, dict) or not isinstance(layout.get("fields"), dict):
            raise TypeError(f"manifest {label} fields must be an object for {name}")


@dataclass
class Manifest:
    type_map_version: int
    abi_profile: str
    library_file: str
    library_sha256: str
    source_path: str
    source_commit: str | None
    backend: str
    headers: dict[str, str]
    headers_known: bool
    bindings: dict[str, BindingRecord]
    layouts: dict[str, StructLayout]
    live_checks: dict[str, dict[str, JsonValue]] = field(default_factory=dict)
    metal_sources: dict[str, str] = field(default_factory=dict)
    # Tensor-parallel header/layout/bindings, probed only when ds4_tp.h exists.
    tp_headers: dict[str, str] = field(default_factory=dict)
    tp_headers_known: bool = False
    tp_layouts: dict[str, StructLayout] = field(default_factory=dict)
    tp_bindings: dict[str, BindingRecord] = field(default_factory=dict)

    @classmethod
    def read(cls, path: Path) -> Manifest:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise TypeError("manifest must be a JSON object")
        if "abi_profile" not in data:
            raise ValueError("manifest abi_profile is missing; rebuild with `ds4py build`")
        if not isinstance(data["abi_profile"], str) or data["abi_profile"] not in PROFILE_STRUCTS:
            raise ValueError(f"unknown manifest abi_profile {data['abi_profile']!r}")
        _require_object_sections(
            data, ("headers", "bindings", "layouts", "metal_sources", "tp_headers", "tp_layouts", "tp_bindings")
        )
        _require_string_map(data, ("headers", "metal_sources", "tp_headers"))
        if data.get("source_commit") is not None and not isinstance(data["source_commit"], str):
            raise TypeError("manifest source_commit must be a string or null")
        _require_layouts(data, "layouts", "layout")
        _require_layouts(data, "tp_layouts", "tp layout")
        _validate_live_checks(data.get("live_checks", {}))
        data["bindings"] = {name: BindingRecord(**record) for name, record in data["bindings"].items()}
        data["layouts"] = {name: StructLayout(**layout) for name, layout in data["layouts"].items()}
        data["tp_bindings"] = {name: BindingRecord(**record) for name, record in data.get("tp_bindings", {}).items()}
        data["tp_layouts"] = {name: StructLayout(**layout) for name, layout in data.get("tp_layouts", {}).items()}
        return cls(**data)

    def write(self, path: Path) -> None:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=path.parent,
                prefix=f".{path.name}.",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(asdict(self), stream, indent=2)
                stream.write("\n")
            os.replace(temporary, path)  # noqa: PTH105 - Keep the atomic OS seam patchable in tests.
        finally:
            if temporary is not None:  # ty: ignore[redundant-condition-strict]  # Early failures precede assignment.
                temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Validation:
    available: frozenset[str]
    absent: frozenset[str]
    warnings: tuple[str, ...]


def profile_binding_required(profile: str, name: str) -> bool:
    """Return the profile's effective requirement for one binding."""
    if profile not in PROFILE_REQUIRED_BINDINGS:
        raise AbiMismatch(f"unknown abi_profile {profile!r}." + _REBUILD)
    return name in PROFILE_REQUIRED_BINDINGS[profile]


def binding_required(m: Manifest, name: str) -> bool:
    """Return effective requiredness, including requirements added by a profile."""
    return m.bindings[name].required or profile_binding_required(m.abi_profile, name)


def _expected_layouts(m: Manifest) -> dict[str, StructLayout]:
    if m.abi_profile not in PROFILE_STRUCTS:
        raise AbiMismatch(f"unknown abi_profile {m.abi_profile!r}." + _REBUILD)
    return {name: struct_layout(cls) for name, cls in PROFILE_STRUCTS[m.abi_profile].items()}


def _validate_binding(m: Manifest, binding: Binding, effective_required: frozenset[str]) -> bool:
    record = m.bindings.get(binding.name)
    if record is None:
        raise AbiMismatch(f"{binding.name}: no probe result recorded." + _REBUILD)
    if record.prototype != binding.normalized:
        raise AbiMismatch(
            f"{binding.name}: the library was probed with\n  {record.prototype}"
            f"\nbut ds4py declares\n  {binding.normalized}" + _REBUILD
        )
    if type(record.ok) is not bool:
        raise AbiMismatch(f"{binding.name}: probe result must be a boolean." + _REBUILD)
    if not record.ok and (binding.required or binding.name in effective_required):
        raise AbiMismatch(f"{binding.name}: required signature probe failed: {record.message}" + _REBUILD)
    return record.ok


def _validate_layout(m: Manifest, name: str, expected: StructLayout) -> None:
    actual = m.layouts.get(name)
    if actual is None:
        raise AbiMismatch(f"{name}: no layout recorded." + _REBUILD)
    if actual.size != expected.size:
        raise AbiMismatch(f"{name}: size {actual.size} differs from {expected.size}." + _REBUILD)
    for field_name, offset in expected.fields.items():
        recorded = actual.fields.get(field_name)
        if recorded != offset:
            raise AbiMismatch(f"{name}.{field_name}: offset {recorded} differs from {offset}." + _REBUILD)


def _validate_tp_layout(m: Manifest, name: str, expected: StructLayout) -> None:
    actual = m.tp_layouts.get(name)
    if actual is None:
        raise AbiMismatch(f"{name}: no tensor-parallel layout recorded." + _REBUILD)
    if actual.size != expected.size:
        raise AbiMismatch(f"{name}: size {actual.size} differs from {expected.size}." + _REBUILD)
    for field_name, offset in expected.fields.items():
        recorded = actual.fields.get(field_name)
        if recorded != offset:
            raise AbiMismatch(f"{name}.{field_name}: offset {recorded} differs from {offset}." + _REBUILD)


def validate(
    m: Manifest,
    *,
    lib_sha256: str,
    bindings: Sequence[Binding],
    tp_bindings: Sequence[Binding] = (),
) -> Validation:
    expected_layouts = _expected_layouts(m)
    effective_required = PROFILE_REQUIRED_BINDINGS[m.abi_profile]
    if m.backend == "metal" and (not isinstance(m.metal_sources, dict) or not m.metal_sources):
        raise AbiMismatch("Metal shader records are missing or invalid." + _REBUILD)
    if m.type_map_version != TYPE_MAP_VERSION:
        raise AbiMismatch("type-map version differs from the installed version." + _REBUILD)
    if m.library_sha256 != lib_sha256:
        raise AbiMismatch("library SHA-256 differs from its manifest." + _REBUILD)
    available, absent = set(), set()
    for binding in bindings:
        ok = _validate_binding(m, binding, effective_required)
        (available if ok else absent).add(binding.name)
    for name, expected in expected_layouts.items():
        _validate_layout(m, name, expected)
    # Tensor-parallel structs are probed only when ds4_tp.h exists. A present
    # header must carry a matching ds4_tp_identity layout; a missing header
    # skips the check entirely (old FORK).
    if m.tp_headers:
        for name, expected in {name: struct_layout(cls) for name, cls in TP_STRUCTS.items()}.items():
            _validate_tp_layout(m, name, expected)
    for binding in tp_bindings:
        record = m.tp_bindings.get(binding.name)
        if record is None or not record.ok:
            absent.add(binding.name)
            continue
        if record.prototype != binding.normalized:
            raise AbiMismatch(
                f"{binding.name}: the library was probed with\n  {record.prototype}"
                f"\nbut ds4py declares\n  {binding.normalized}" + _REBUILD
            )
        available.add(binding.name)
    warnings = tuple(
        f"unknown header {name}: {digest[:12]}"
        for name, digest in m.headers.items()
        if not any(known.get(name) == digest for known in KNOWN_HEADERS)
    ) + tuple(
        f"unknown tensor-parallel header {name}: {digest[:12]}"
        for name, digest in m.tp_headers.items()
        if not any(known.get(name) == digest for known in KNOWN_TP_HEADERS)
    )
    return Validation(frozenset(available), frozenset(absent), warnings)
