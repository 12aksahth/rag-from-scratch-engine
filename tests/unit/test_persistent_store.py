"""Unit tests for PersistentVectorStore persistence, updates, deletion, and corruption recovery."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.chunking.models import Chunk
from backend.vector_store import CorruptedIndexError, PersistentVectorStore, VectorMathError


def _chunk(idx: int, text: str, file_type: str = "txt") -> Chunk:
    return Chunk(
        text=text,
        chunk_id=f"chk_{idx}",
        doc_id="doc_p",
        chunk_index=idx,
        start_char=idx * 10,
        end_char=idx * 10 + len(text),
        metadata={
            "filename": f"f{idx}.{file_type}",
            "file_type": file_type,
            "page_number": idx + 1,
        },
    )


def test_persistent_store_save_load_update_delete(tmp_path: Path) -> None:
    store_dir = tmp_path / "vstore"
    store = PersistentVectorStore(store_dir)
    assert store.count() == 0

    c0, c1, c2 = _chunk(0, "alpha", "md"), _chunk(1, "beta", "pdf"), _chunk(2, "gamma", "txt")
    embs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
    store.add([c0, c1, c2], embs)
    assert store.count() == 3

    # Reload from disk into a fresh instance
    reloaded = PersistentVectorStore(store_dir)
    assert reloaded.count() == 3
    assert reloaded.dimension == 2
    batch = reloaded.get_batch(["chk_0", "missing", "chk_2"])
    assert batch[0] is not None and batch[0].chunk.text == "alpha"
    assert batch[1] is None
    assert batch[2] is not None and batch[2].chunk.text == "gamma"

    # Update existing record and verify persistence
    c1_new = _chunk(1, "beta updated", "pdf")
    reloaded.update(c1_new, np.array([1.0, 0.0], dtype=np.float32))
    reloaded_again = PersistentVectorStore(store_dir)
    rec1 = reloaded_again.get("chk_1")
    assert rec1 is not None and rec1.chunk.text == "beta updated"

    # Batch delete and rebuild_index
    removed = reloaded_again.delete(["chk_0", "nonexistent"])
    assert removed == 1
    assert reloaded_again.count() == 2
    reloaded_again.rebuild_index()

    final = PersistentVectorStore(store_dir)
    assert final.count() == 2
    assert final.get("chk_0") is None

    # Metadata-filtered search
    res = final.search(
        np.array([1.0, 0.0], dtype=np.float32),
        top_k=2,
        metadata_filter={"file_type": "pdf"},
    )
    assert len(res) == 1
    assert res[0].chunk.chunk_id == "chk_1"


def test_persistent_store_corrupted_states(tmp_path: Path) -> None:
    store_dir = tmp_path / "corrupt_store"
    store = PersistentVectorStore(store_dir)
    store.add([_chunk(0, "ok")], np.array([[1.0, 0.0]], dtype=np.float32))

    # 1. Checksum tampering
    emb_path = store_dir / "embeddings.npy"
    with emb_path.open("wb") as f:
        np.save(f, np.array([[0.0, 1.0]], dtype=np.float32), allow_pickle=False)
    with pytest.raises(CorruptedIndexError, match="checksum"):
        PersistentVectorStore(store_dir)

    # 2. Missing embeddings file
    emb_path.unlink()
    with pytest.raises(CorruptedIndexError, match="Missing embeddings"):
        PersistentVectorStore(store_dir)

    # 3. Unsupported version
    manifest_path = store_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["storage_version"] = "99.0.0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CorruptedIndexError, match="Unsupported storage_version"):
        PersistentVectorStore(store_dir)

    # 4. Invalid JSON
    manifest_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CorruptedIndexError):
        PersistentVectorStore(store_dir)

    # 5. Dimension mismatch on add
    clean_store = PersistentVectorStore(tmp_path / "dim_store")
    clean_store.add([_chunk(0, "ok")], np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(VectorMathError):
        clean_store.add([_chunk(1, "bad")], np.array([[1.0, 0.0, 0.0]], dtype=np.float32))

    # 6. Simulated interrupted two-file save (manifest updated, embeddings stale -> checksum mismatch)
    interrupted_dir = tmp_path / "interrupted_store"
    interrupted = PersistentVectorStore(interrupted_dir)
    interrupted.add([_chunk(0, "v1")], np.array([[1.0, 0.0]], dtype=np.float32))
    # Simulate stale .tmp leftover + out-of-sync embeddings
    (interrupted_dir / "manifest.json.tmp").write_text("partial", encoding="utf-8")
    with (interrupted_dir / "embeddings.npy").open("wb") as f:
        np.save(f, np.array([[0.5, 0.5]], dtype=np.float32), allow_pickle=False)
    with pytest.raises(CorruptedIndexError, match="checksum"):
        PersistentVectorStore(interrupted_dir)

    # 7. Missing checksum in non-empty manifest must fail
    no_sha_dir = tmp_path / "no_sha_store"
    PersistentVectorStore(no_sha_dir).add(
        [_chunk(0, "ok")], np.array([[1.0, 0.0]], dtype=np.float32)
    )
    no_sha_manifest = no_sha_dir / "manifest.json"
    data = json.loads(no_sha_manifest.read_text(encoding="utf-8"))
    data["embeddings_sha256"] = ""
    no_sha_manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CorruptedIndexError, match="SHA-256"):
        PersistentVectorStore(no_sha_dir)

    # 8. Empty manifest with stale embeddings.npy, non-empty checksum, or non-null dimension
    empty_dir = tmp_path / "empty_roundtrip"
    empty_store = PersistentVectorStore(empty_dir)
    empty_store.save()
    assert PersistentVectorStore(empty_dir).count() == 0

    with (empty_dir / "embeddings.npy").open("wb") as f:
        np.save(f, np.array([[1.0, 0.0]], dtype=np.float32), allow_pickle=False)
    with pytest.raises(CorruptedIndexError, match="Stale embeddings"):
        PersistentVectorStore(empty_dir)
    (empty_dir / "embeddings.npy").unlink()

    empty_manifest_path = empty_dir / "manifest.json"
    em_data = json.loads(empty_manifest_path.read_text(encoding="utf-8"))
    em_data["dimension"] = 4
    empty_manifest_path.write_text(json.dumps(em_data), encoding="utf-8")
    with pytest.raises(CorruptedIndexError, match="Empty manifest"):
        PersistentVectorStore(empty_dir)

    # 9. Malformed metadata in record entry
    bad_meta_dir = tmp_path / "bad_meta"
    PersistentVectorStore(bad_meta_dir).add(
        [_chunk(0, "ok")], np.array([[1.0, 0.0]], dtype=np.float32)
    )
    bm_path = bad_meta_dir / "manifest.json"
    bm_data = json.loads(bm_path.read_text(encoding="utf-8"))
    bm_data["records"][0]["metadata"] = ["not-a-dict"]
    bm_path.write_text(json.dumps(bm_data), encoding="utf-8")
    with pytest.raises(CorruptedIndexError, match="Malformed record"):
        PersistentVectorStore(bad_meta_dir)
