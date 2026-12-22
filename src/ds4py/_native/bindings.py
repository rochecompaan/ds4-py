"""The M1 native declarations and installed extension declaration discovery."""

from dataclasses import dataclass, replace
from importlib import metadata

from .typemap import ctypes_signature, parse_prototype

ENTRY_POINT_GROUP = "ds4py.bindings"


@dataclass(frozen=True)
class Binding:
    name: str
    prototype: str
    required: bool = True
    source: str = "core"
    opaque_options: bool = False

    def __post_init__(self) -> None:
        parsed = parse_prototype(self.prototype)
        if parsed.name != self.name:
            raise ValueError(f"binding {self.name} has prototype for {parsed.name}")
        ctypes_signature(parsed)

    @property
    def normalized(self) -> str:
        return str(parse_prototype(self.prototype))


# Prototypes retain the pinned upstream header's parameter names.
CORE_BINDINGS: tuple[Binding, ...] = (
    Binding(
        "ds4_engine_open",
        "int ds4_engine_open(ds4_engine **out, const ds4_engine_options *opt)",
        opaque_options=True,
    ),
    Binding("ds4_engine_close", "void ds4_engine_close(ds4_engine *e)"),
    Binding("ds4_engine_model_name", "const char *ds4_engine_model_name(ds4_engine *e)"),
    Binding("ds4_engine_model_id", "int ds4_engine_model_id(ds4_engine *e)"),
    Binding("ds4_engine_is_deepseek41", "bool ds4_engine_is_deepseek41(ds4_engine *e)"),
    Binding("ds4_engine_is_glm_dsa", "bool ds4_engine_is_glm_dsa(ds4_engine *e)"),
    Binding("ds4_engine_is_qwen4", "bool ds4_engine_is_qwen4(ds4_engine *e)"),
    Binding(
        "ds4_engine_is_qwen4_35b",
        "bool ds4_engine_is_qwen4_35b(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_is_mellum",
        "bool ds4_engine_is_mellum(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_is_mistral5",
        "bool ds4_engine_is_mistral5(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_mistral5_model_id",
        "const char *ds4_engine_mistral5_model_id(ds4_engine *e)",
        required=False,
    ),
    Binding("ds4_engine_has_vision", "bool ds4_engine_has_vision(ds4_engine *e)"),
    Binding(
        "ds4_engine_embd_dim",
        "int ds4_engine_embd_dim(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_routed_quant_bits",
        "int ds4_engine_routed_quant_bits(ds4_engine *e)",
    ),
    Binding("ds4_engine_mtp_draft_tokens", "int ds4_engine_mtp_draft_tokens(ds4_engine *e)"),
    Binding(
        "ds4_engine_mtp_exact_sampling",
        "bool ds4_engine_mtp_exact_sampling(ds4_engine *e)",
        required=False,
    ),
    Binding("ds4_engine_vocab_size", "int ds4_engine_vocab_size(ds4_engine *e)"),
    Binding(
        "ds4_engine_model_bytes",
        "uint64_t ds4_engine_model_bytes(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_layer_count",
        "int ds4_engine_layer_count(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_tp_gate_schedule",
        "void ds4_engine_tp_gate_schedule(ds4_engine *e, uint32_t *start, uint32_t *step, uint32_t *per_token, uint64_t *mask)",
        required=False,
    ),
    Binding(
        "ds4_tokenize_text",
        "void ds4_tokenize_text(ds4_engine *e, const char *text, ds4_tokens *out)",
    ),
    Binding(
        "ds4_tokenize_rendered_chat",
        "void ds4_tokenize_rendered_chat(ds4_engine *e, const char *text, ds4_tokens *out)",
    ),
    Binding("ds4_chat_begin", "void ds4_chat_begin(ds4_engine *e, ds4_tokens *tokens)"),
    Binding(
        "ds4_chat_append_think_prefix",
        "void ds4_chat_append_think_prefix(ds4_engine *e, ds4_tokens *tokens, ds4_think_mode mode)",
    ),
    Binding(
        "ds4_chat_append_message",
        "void ds4_chat_append_message(ds4_engine *e, ds4_tokens *tokens, const char *role, const char *content)",
    ),
    Binding(
        "ds4_chat_append_assistant_prefix",
        "void ds4_chat_append_assistant_prefix(ds4_engine *e, ds4_tokens *tokens, ds4_think_mode think_mode)",
    ),
    Binding(
        "ds4_qwen4_reasoning_effort_text",
        "const char *ds4_qwen4_reasoning_effort_text(ds4_think_mode mode)",
    ),
    Binding(
        "ds4_apply_qwen4_sampling_defaults",
        "void ds4_apply_qwen4_sampling_defaults(ds4_engine *e, ds4_think_mode mode, ds4_sampling_options *options)",
        required=False,
    ),
    Binding("ds4_token_text", "char *ds4_token_text(ds4_engine *e, int token, size_t *len)"),
    Binding("ds4_token_eos", "int ds4_token_eos(ds4_engine *e)"),
    Binding("ds4_token_is_stop", "bool ds4_token_is_stop(ds4_engine *e, int token)"),
    Binding(
        "ds4_token_is_stop_for_think_mode",
        "bool ds4_token_is_stop_for_think_mode(ds4_engine *e, int token, ds4_think_mode mode)",
    ),
    Binding("ds4_tokens_free", "void ds4_tokens_free(ds4_tokens *tv)"),
    Binding("ds4_tokens_push", "void ds4_tokens_push(ds4_tokens *tv, int token)"),
    Binding(
        "ds4_session_create",
        "int ds4_session_create(ds4_session **out, ds4_engine *e, int ctx_size)",
    ),
    Binding("ds4_session_free", "void ds4_session_free(ds4_session *s)"),
    Binding(
        "ds4_session_sync",
        "int ds4_session_sync(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen)",
    ),
    Binding(
        "ds4_session_set_progress",
        "void ds4_session_set_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud)",
    ),
    Binding(
        "ds4_session_set_display_progress",
        "void ds4_session_set_display_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud)",
    ),
    Binding(
        "ds4_session_set_cancel",
        "void ds4_session_set_cancel(ds4_session *s, ds4_session_cancel_fn fn, void *ud)",
    ),
    Binding(
        "ds4_session_begin_sampling",
        "void ds4_session_begin_sampling(ds4_session *s, float presence_penalty)",
        required=False,
    ),
    Binding(
        "ds4_session_note_output",
        "void ds4_session_note_output(ds4_session *s, int token)",
        required=False,
    ),
    Binding(
        "ds4_session_sample",
        "int ds4_session_sample(ds4_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng)",
    ),
    Binding("ds4_session_argmax", "int ds4_session_argmax(ds4_session *s)"),
    Binding(
        "ds4_session_eval",
        "int ds4_session_eval(ds4_session *s, int token, char *err, size_t errlen)",
    ),
    Binding(
        "ds4_session_eval_speculative",
        "int ds4_session_eval_speculative(ds4_session *s, int first_token, int max_tokens, int eos_token, float temperature, int top_k, float top_p, float min_p, uint64_t *rng, int *accepted, int accepted_cap, char *err, size_t errlen)",
        required=False,
    ),
    Binding("ds4_session_rewind", "void ds4_session_rewind(ds4_session *s, int pos)"),
    Binding("ds4_session_pos", "int ds4_session_pos(ds4_session *s)"),
    Binding("ds4_session_ctx", "int ds4_session_ctx(ds4_session *s)"),
    Binding("ds4_session_tokens", "const ds4_tokens *ds4_session_tokens(ds4_session *s)"),
    Binding(
        "ds4_session_common_prefix",
        "int ds4_session_common_prefix(ds4_session *s, const ds4_tokens *prompt)",
    ),
    Binding("ds4_session_invalidate", "void ds4_session_invalidate(ds4_session *s)"),
    Binding(
        "ds4_session_checkpoint_valid",
        "bool ds4_session_checkpoint_valid(const ds4_session *s)",
    ),
    Binding(
        "ds4_session_save_snapshot",
        "int ds4_session_save_snapshot(ds4_session *s, ds4_session_snapshot *snap, char *err, size_t errlen)",
    ),
    Binding(
        "ds4_session_load_snapshot",
        "int ds4_session_load_snapshot(ds4_session *s, const ds4_session_snapshot *snap, char *err, size_t errlen)",
    ),
    Binding(
        "ds4_session_snapshot_free",
        "void ds4_session_snapshot_free(ds4_session_snapshot *snap)",
    ),
    Binding(
        "ds4_session_supports_payload",
        "bool ds4_session_supports_payload(ds4_session *s)",
        required=False,
    ),
    Binding(
        "ds4_session_payload_bytes",
        "uint64_t ds4_session_payload_bytes(ds4_session *s)",
    ),
    Binding(
        "ds4_session_stage_payload",
        "int ds4_session_stage_payload(ds4_session *s, ds4_session_payload_file *out, char *err, size_t errlen)",
    ),
    Binding(
        "ds4_session_write_staged_payload",
        "int ds4_session_write_staged_payload(const ds4_session_payload_file *payload, FILE *fp, char *err, size_t errlen)",
    ),
    Binding(
        "ds4_session_payload_file_free",
        "void ds4_session_payload_file_free(ds4_session_payload_file *payload)",
    ),
    Binding(
        "ds4_session_load_payload",
        "int ds4_session_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen)",
    ),
    Binding(
        "ds4_session_copy_logits",
        "int ds4_session_copy_logits(ds4_session *s, float *out, int cap)",
    ),
    Binding(
        "ds4_session_set_logits",
        "int ds4_session_set_logits(ds4_session *s, const float *logits, int n)",
    ),
    Binding(
        "ds4_think_mode_for_context",
        "ds4_think_mode ds4_think_mode_for_context(ds4_think_mode mode, int ctx_size)",
    ),
    Binding(
        "ds4_think_mode_parse_level",
        "bool ds4_think_mode_parse_level(const char *text, ds4_think_mode *out)",
    ),
    Binding(
        "ds4_engine_vision_encode_file",
        "int ds4_engine_vision_encode_file(ds4_engine *e, const char *path, ds4_vision_embedding *out, char *error, size_t error_cap)",
        required=False,
    ),
    Binding(
        "ds4_engine_vision_encode_memory",
        "int ds4_engine_vision_encode_memory(ds4_engine *e, const uint8_t *encoded, size_t encoded_len, ds4_vision_embedding *out, char *error, size_t error_cap)",
        required=False,
    ),
    Binding(
        "ds4_vision_embedding_free",
        "void ds4_vision_embedding_free(ds4_vision_embedding *embedding)",
        required=False,
    ),
    Binding(
        "ds4_prompt_append_vision",
        "int ds4_prompt_append_vision(ds4_engine *e, ds4_tokens *tokens, ds4_vision_span *span, ds4_vision_embedding *embedding, char *error, size_t error_cap)",
        required=False,
    ),
    Binding(
        "ds4_chat_append_multimodal_message",
        "int ds4_chat_append_multimodal_message(ds4_engine *e, ds4_tokens *tokens, const char *role, const char *const *text_parts, ds4_vision_embedding *embeddings, size_t image_count, ds4_vision_span *spans, char *error, size_t error_cap)",
        required=False,
    ),
    Binding(
        "ds4_session_sync_multimodal",
        "int ds4_session_sync_multimodal(ds4_session *s, const ds4_tokens *prompt, const ds4_vision_span *images, size_t image_count, char *err, size_t errlen)",
        required=False,
    ),
    Binding(
        "ds4_session_vision_prefix_matches",
        "bool ds4_session_vision_prefix_matches(const ds4_session *s, const ds4_vision_span *images, size_t image_count)",
        required=False,
    ),
    Binding(
        "ds4_session_vision_state_matches",
        "bool ds4_session_vision_state_matches(const ds4_session *s, const ds4_vision_span *images, size_t image_count)",
        required=False,
    ),
    Binding(
        "ds4_session_vision_fingerprint_prefix_matches",
        "bool ds4_session_vision_fingerprint_prefix_matches(const ds4_session *s, const ds4_vision_span *images, size_t image_count)",
        required=False,
    ),
    Binding(
        "ds4_session_rebase_vision_state",
        "bool ds4_session_rebase_vision_state(const ds4_session *s, ds4_vision_span *images, size_t image_count)",
        required=False,
    ),
    Binding(
        "ds4_session_has_vision_state",
        "bool ds4_session_has_vision_state(const ds4_session *s)",
        required=False,
    ),
)


# Tensor-parallel transport declarations live in the optional ds4_tp.h header,
# probed separately from CORE_BINDINGS so old FORK sources without ds4_tp.h
# (or these symbols) still configure, build, and run the old families. Every
# TP binding is optional; the TP module checks availability before use.
TP_BINDINGS: tuple[Binding, ...] = (
    Binding(
        "ds4_tp_enabled",
        "bool ds4_tp_enabled(const ds4_tp_options *opt)",
        required=False,
        source="tp",
    ),
    Binding(
        "ds4_tp_validate_engine_options",
        "int ds4_tp_validate_engine_options(const ds4_engine_options *opt, char *err, size_t errlen)",
        required=False,
        source="tp",
    ),
    Binding(
        "ds4_tp_create",
        "int ds4_tp_create(ds4_tp **out, const ds4_tp_options *opt, const ds4_tp_identity *id, char *err, size_t errlen)",
        required=False,
        source="tp",
    ),
    Binding(
        "ds4_tp_free",
        "void ds4_tp_free(ds4_tp *tp)",
        required=False,
        source="tp",
    ),
    Binding(
        "ds4_tp_rank",
        "int ds4_tp_rank(const ds4_tp *tp)",
        required=False,
        source="tp",
    ),
    Binding(
        "ds4_tp_is_rdma",
        "bool ds4_tp_is_rdma(const ds4_tp *tp)",
        required=False,
        source="tp",
    ),
    Binding(
        "ds4_tp_send_stop",
        "int ds4_tp_send_stop(ds4_tp *tp)",
        required=False,
        source="tp",
    ),
    Binding(
        "ds4_tp_worker_run",
        "int ds4_tp_worker_run(ds4_engine *engine, const ds4_tp_options *opt)",
        required=False,
        source="tp",
    ),
    Binding(
        "ds4_engine_tp_bind",
        "int ds4_engine_tp_bind(ds4_engine *e, ds4_tp *tp, char *err, size_t errlen)",
        required=False,
        source="tp",
    ),
)


def discover_extension_bindings() -> tuple[Binding, ...]:
    """Load installed declarations, rejecting core names and incompatible ABIs.

    Compatible duplicates retain the first declaration's position and source,
    and are required if any provider requires them.
    """
    core_names = {binding.name for binding in CORE_BINDINGS}
    found: dict[str, Binding] = {}
    for entry_point in metadata.entry_points(group=ENTRY_POINT_GROUP):
        for binding in entry_point.load():
            if not isinstance(binding, Binding):
                raise TypeError(f"{entry_point.name} must provide Binding records")
            if binding.name in core_names:
                raise ValueError(f"extension {entry_point.name} redeclares core binding {binding.name}")
            previous = found.get(binding.name)
            if previous is None:
                found[binding.name] = replace(binding, source=entry_point.name)
            elif previous.normalized != binding.normalized:
                raise ValueError(f"conflicting extension prototypes for {binding.name}")
            elif binding.required and not previous.required:
                found[binding.name] = replace(previous, required=True)
    return tuple(found.values())


def all_bindings() -> tuple[Binding, ...]:
    """Return core declarations followed by installed extensions."""
    return CORE_BINDINGS + discover_extension_bindings()
