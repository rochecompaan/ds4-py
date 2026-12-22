"""Native vision ownership and ctypes layout contracts."""

from typing import Any

import pytest

from ds4py._native.structs import VisionEmbedding, VisionSpan, struct_layout
from ds4py.errors import EngineError, VisionUnsupported


def test_vision_embedding_layout_matches_native() -> None:
    """Pin the exact ds4_vision_embedding layout on this ABI."""
    layout = struct_layout(VisionEmbedding)
    assert layout.size == 72
    assert layout.fields == {
        "data": 0,
        "token_count": 8,
        "layout": 12,
        "grid_width": 16,
        "grid_height": 20,
        "width": 24,
        "height": 28,
        "content_width": 32,
        "content_height": 36,
        "fingerprint": 40,
    }


def test_vision_span_layout_matches_native() -> None:
    """Pin the exact ds4_vision_span layout on this ABI."""
    layout = struct_layout(VisionSpan)
    assert layout.size == 80
    assert layout.fields["token_start"] == 0
    assert layout.fields["embedding.data"] == 8
    assert layout.fields["embedding.fingerprint"] == 48


def _encode(engine: Any, handle: Any, data: bytes = b"image") -> Any:
    return engine.encode_vision(data)


def test_encode_owns_and_closes_once(stub_engine: Any) -> None:
    engine, handle = stub_engine
    embedding = _encode(engine, handle)
    assert handle.stub_vision_allocs() == 1
    assert handle.stub_vision_live() == 1
    embedding.close()
    embedding.close()  # Idempotent: never double-free.
    assert handle.stub_vision_frees() == 1
    assert handle.stub_vision_live() == 0


def test_encode_error_raises_without_allocating(stub_engine: Any) -> None:
    engine, handle = stub_engine
    handle.stub_fail_encode(1, 0)
    with pytest.raises(VisionUnsupported, match="encode rejected"):
        engine.encode_vision(b"image")
    assert handle.stub_vision_live() == 0


def test_encode_empty_result_raises_without_leaking(stub_engine: Any) -> None:
    engine, handle = stub_engine
    handle.stub_fail_encode(0, 1)
    with pytest.raises(VisionUnsupported, match="empty"):
        engine.encode_vision(b"image")
    assert handle.stub_vision_live() == 0


@pytest.mark.parametrize(("mode", "label"), [(1, "nan"), (2, "inf")])
def test_encode_nonfinite_rejected_and_freed(stub_engine: Any, mode: int, label: str) -> None:
    engine, handle = stub_engine
    handle.stub_nonfinite_encode(mode)
    with pytest.raises(VisionUnsupported, match="non-finite"):
        engine.encode_vision(b"image")
    # The native buffer was allocated then freed exactly once.
    assert handle.stub_vision_live() == 0


def test_encode_fails_closed_without_embd_dim(stub_engine_no_embd_dim: Any) -> None:
    engine, handle = stub_engine_no_embd_dim
    with pytest.raises(VisionUnsupported, match="ds4_engine_embd_dim"):
        engine.encode_vision(b"image")
    assert handle.stub_vision_live() == 0


def test_has_vision_encoder_requires_has_vision_state(stub_engine_no_has_vision_state: Any) -> None:
    engine, _ = stub_engine_no_has_vision_state
    assert engine.info().has_vision  # STUB_HAS_VISION
    assert not engine.has_vision_encoder()  # ds4_session_has_vision_state missing


def test_append_transfers_ownership_then_session_frees(stub_engine: Any) -> None:
    engine, handle = stub_engine
    session = engine.create_session(64)
    embeddings = [engine.encode_vision(b"one"), engine.encode_vision(b"two")]
    _delta, spans = session.append_multimodal("user", ["", "", ""], embeddings, [])
    assert len(spans) == 2
    assert handle.stub_vision_live() == 2  # Session now owns both.
    for embedding in embeddings:
        embedding.close()  # No-op: ownership was transferred.
    assert handle.stub_vision_live() == 2
    assert [span.token_start for span in spans] == [0, 4]
    session.clear_vision_spans()
    assert handle.stub_vision_live() == 0


@pytest.mark.parametrize("fail_index", [0, 1, 2])
def test_append_rollback_at_every_image_index(stub_engine: Any, fail_index: int) -> None:
    engine, handle = stub_engine
    session = engine.create_session(64)
    embeddings = [engine.encode_vision(b"a"), engine.encode_vision(b"b"), engine.encode_vision(b"c")]
    handle.stub_fail_append_image(fail_index)
    with pytest.raises(EngineError, match="append rejected"):
        session.append_multimodal("user", ["", "", "", ""], embeddings, [])
    # Failure restores every embedding's ownership; the session retained nothing.
    assert handle.stub_vision_live() == 3
    for embedding in embeddings:
        embedding.close()
    assert handle.stub_vision_live() == 0


def test_sync_multimodal_and_has_vision_state(stub_engine: Any) -> None:
    engine, handle = stub_engine
    session = engine.create_session(64)
    embeddings = [engine.encode_vision(b"one")]
    delta, _spans = session.append_multimodal("user", ["before", "after"], embeddings, [])
    assert not session.has_vision_state()
    assert session.sync_multimodal([7, 9, *delta]).name == "DONE"
    assert handle.stub_sync_multimodal_calls() == 1
    assert session.has_vision_state()
    session.clear_vision_spans()
    assert handle.stub_vision_live() == 0


def test_close_frees_retained_spans(stub_engine: Any) -> None:
    engine, handle = stub_engine
    session = engine.create_session(64)
    embeddings = [engine.encode_vision(b"one"), engine.encode_vision(b"two")]
    session.append_multimodal("user", ["", "", ""], embeddings, [])
    assert handle.stub_vision_live() == 2
    session.close()
    assert handle.stub_vision_live() == 0


def test_set_vision_spans_reuses_data_without_double_free(stub_engine: Any) -> None:
    engine, handle = stub_engine
    session = engine.create_session(64)
    embeddings = [engine.encode_vision(b"one"), engine.encode_vision(b"two")]
    _, spans = session.append_multimodal("user", ["", "", ""], embeddings, [])
    # Rebase positions (replacement) reuses the same retained data.
    session.set_vision_spans(tuple(span.shifted(10) for span in spans))
    assert handle.stub_vision_live() == 2  # No free during rebase.
    session.clear_vision_spans()
    assert handle.stub_vision_live() == 0


def test_prune_vision_pool_frees_dropped_embeddings(stub_engine: Any) -> None:
    engine, handle = stub_engine
    session = engine.create_session(64)
    embeddings = [engine.encode_vision(b"one"), engine.encode_vision(b"two")]
    _, spans = session.append_multimodal("user", ["", "", ""], embeddings, [])
    assert handle.stub_vision_live() == 2
    # A compaction drops the second image; the commit prunes its pool entry.
    session.set_vision_spans([spans[0]])
    assert handle.stub_vision_live() == 2  # Not freed before the commit.
    session.prune_vision_pool()
    assert handle.stub_vision_live() == 1


def test_prune_vision_pool_keeps_originals_until_commit(stub_engine: Any) -> None:
    engine, handle = stub_engine
    session = engine.create_session(64)
    embeddings = [engine.encode_vision(b"one"), engine.encode_vision(b"two")]
    _, spans = session.append_multimodal("user", ["", "", ""], embeddings, [])
    # A failed replacement temporarily drops the second image, then rolls back.
    session.set_vision_spans([spans[0]])
    assert handle.stub_vision_live() == 2  # Pool retains the originals for rollback.
    session.set_vision_spans(spans)  # rollback restores the full span set
    session.prune_vision_pool()
    assert handle.stub_vision_live() == 2  # Nothing was freed.


def test_render_multimodal_empty_delta_closes_transient_embeddings(stub_engine: Any) -> None:
    engine, handle = stub_engine
    handle.stub_empty_append(1)
    delta, spans = engine.render_multimodal([], "user", ["describe", ""], [b"image"])
    assert delta == []
    assert spans == ()
    # The transient embedding was closed deterministically, not leaked.
    assert handle.stub_vision_live() == 0
