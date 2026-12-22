from dataclasses import FrozenInstanceError
from importlib.metadata import EntryPoint
from typing import Any, cast

import pytest

from ds4py._native import bindings, typemap


def test_core_bindings_include_the_optional_probes() -> None:
    names = [b.name for b in bindings.CORE_BINDINGS]
    assert len(names) == len(set(names)) == 77
    optional = {
        "ds4_engine_is_mellum",
        "ds4_session_supports_payload",
        "ds4_engine_is_qwen4_35b",
        "ds4_engine_is_mistral5",
        "ds4_engine_mistral5_model_id",
        "ds4_engine_embd_dim",
        "ds4_engine_model_bytes",
        "ds4_engine_layer_count",
        "ds4_engine_tp_gate_schedule",
        "ds4_apply_qwen4_sampling_defaults",
        "ds4_session_begin_sampling",
        "ds4_session_note_output",
        "ds4_session_eval_speculative",
        "ds4_engine_mtp_exact_sampling",
        "ds4_engine_vision_encode_file",
        "ds4_engine_vision_encode_memory",
        "ds4_vision_embedding_free",
        "ds4_prompt_append_vision",
        "ds4_chat_append_multimodal_message",
        "ds4_session_sync_multimodal",
        "ds4_session_vision_prefix_matches",
        "ds4_session_vision_state_matches",
        "ds4_session_vision_fingerprint_prefix_matches",
        "ds4_session_rebase_vision_state",
        "ds4_session_has_vision_state",
    }
    assert all(b.required for b in bindings.CORE_BINDINGS if b.name not in optional)
    probes = [b for b in bindings.CORE_BINDINGS if b.name in optional]
    assert len(probes) == 25
    assert all(not probe.required and probe.source == "core" for probe in probes)
    assert {
        "ds4_session_sync",
        "ds4_session_save_snapshot",
        "ds4_session_checkpoint_valid",
        "ds4_session_stage_payload",
        "ds4_session_write_staged_payload",
        "ds4_session_payload_file_free",
        "ds4_session_load_payload",
        "ds4_think_mode_parse_level",
        "ds4_chat_begin",
        "ds4_chat_append_think_prefix",
        "ds4_chat_append_message",
        "ds4_chat_append_assistant_prefix",
        "ds4_qwen4_reasoning_effort_text",
    } <= set(names)


def test_every_core_binding_maps_to_ctypes() -> None:
    for b in bindings.CORE_BINDINGS:
        typemap.ctypes_signature(typemap.parse_prototype(b.prototype))


def test_binding_name_must_match_prototype() -> None:
    with pytest.raises(ValueError, match=r"ds4_a|ds4_b"):
        bindings.Binding("ds4_a", "int ds4_b(void)")


def test_binding_rejects_unmapped_types_at_declaration() -> None:
    from ds4py.errors import TypeMapError

    with pytest.raises(TypeMapError, match="ds4_extra"):
        bindings.Binding("ds4_extra", "mystery_t ds4_extra(void)")


def test_binding_normalization_and_immutability() -> None:
    binding = bindings.Binding("ds4_extra", " int ds4_extra( const ds4_tokens* prompt ); ")
    assert binding.normalized == "int ds4_extra(const ds4_tokens *)"
    with pytest.raises(FrozenInstanceError):
        cast("Any", binding).required = False


def test_no_extensions_installed_by_default() -> None:
    assert bindings.discover_extension_bindings() == ()
    assert bindings.all_bindings() == bindings.CORE_BINDINGS


def test_extension_discovered_through_entry_point(ext_site: Any) -> None:
    found = {b.name: b for b in bindings.discover_extension_bindings()}
    assert found["ds4_engine_layer_compress_ratio"].required
    assert not found["ds4_engine_sampling_defaults"].required
    assert found["ds4_engine_layer_compress_ratio"].source == "test_ext"
    combined = bindings.all_bindings()
    assert combined[: len(bindings.CORE_BINDINGS)] == bindings.CORE_BINDINGS
    assert [b.name for b in combined][-2:] == list(found)


def test_extension_may_not_redeclare_a_core_binding(ext_site: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    ds4py_test_ext = importlib.import_module("ds4py_test_ext")
    monkeypatch.setattr(
        ds4py_test_ext,
        "BINDINGS",
        (bindings.Binding("ds4_session_pos", "int ds4_session_pos(ds4_session *s)"),),
    )
    with pytest.raises(ValueError, match="ds4_session_pos"):
        bindings.discover_extension_bindings()


def install_providers(monkeypatch: pytest.MonkeyPatch, *providers: Any) -> None:
    """Use real EntryPoint loading, isolating only the installed provider list."""
    import sys
    from types import ModuleType

    points = []
    for index, declarations in enumerate(providers):
        name = f"binding_provider_{index}"
        module = ModuleType(name)
        cast("Any", module).BINDINGS = declarations
        monkeypatch.setitem(sys.modules, name, module)
        points.append(EntryPoint(name=name, value=f"{name}:BINDINGS", group="ds4py.bindings"))
    monkeypatch.setattr(bindings.metadata, "entry_points", lambda *, group: points)


def test_extension_may_not_redeclare_the_payload_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    install_providers(
        monkeypatch,
        (
            bindings.Binding(
                "ds4_session_supports_payload",
                "bool ds4_session_supports_payload(ds4_session *s)",
                False,
            ),
        ),
    )
    with pytest.raises(ValueError, match="ds4_session_supports_payload"):
        bindings.discover_extension_bindings()


@pytest.mark.parametrize("first_required", [False, True])
@pytest.mark.parametrize("same_provider", [False, True])
def test_compatible_duplicates_merge_requirements_keep_first_source_and_position(
    monkeypatch: pytest.MonkeyPatch, first_required: Any, same_provider: Any
) -> None:
    first = bindings.Binding("ds4_extra", "int ds4_extra(ds4_engine *e)", first_required)
    other = bindings.Binding("ds4_other", "void ds4_other(void)", False)
    duplicate = bindings.Binding("ds4_extra", "int ds4_extra(ds4_engine* engine)", not first_required)
    providers = ((first, other, duplicate),) if same_provider else ((first, other), (duplicate,))
    install_providers(monkeypatch, *providers)
    found = bindings.discover_extension_bindings()
    assert [b.name for b in found] == ["ds4_extra", "ds4_other"]
    assert found[0].required
    assert found[0].source == "binding_provider_0"
    assert found[0].prototype == first.prototype
    assert first.required == first_required


@pytest.mark.parametrize("same_provider", [False, True])
def test_conflicting_extension_prototypes_are_rejected(monkeypatch: pytest.MonkeyPatch, same_provider: Any) -> None:
    first = bindings.Binding("ds4_extra", "int ds4_extra(void)", False)
    conflict = bindings.Binding("ds4_extra", "long ds4_extra(void)")
    providers = ((first, conflict),) if same_provider else ((first,), (conflict,))
    install_providers(monkeypatch, *providers)
    with pytest.raises(ValueError, match="ds4_extra"):
        bindings.discover_extension_bindings()


def test_provider_must_yield_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    install_providers(monkeypatch, ("not a Binding",))
    with pytest.raises(TypeError, match="binding_provider_0"):
        bindings.discover_extension_bindings()
