"""Unit tests for the database cache used by extraction and embedding."""

import zlib

import numpy as np

from corpus_atlas.db import Database


def _item(db: Database, path: str, text: str = "x") -> int:
    item_id = db.upsert_item(file_path=path, file_type="png", content_text=text)
    assert db.get_item(path) is not None
    return item_id


class TestComputeFileHash:
    def test_is_stable_for_identical_bytes(self, tmp_path):
        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"same bytes")
        b.write_bytes(b"same bytes")

        assert Database.compute_file_hash(a) == Database.compute_file_hash(b)

    def test_changes_with_content(self, tmp_path):
        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"one")
        b.write_bytes(b"two")

        assert Database.compute_file_hash(a) != Database.compute_file_hash(b)

    def test_streams_large_files(self, tmp_path):
        payload = b"x" * (2 * 1024 * 1024 + 7)  # crosses several 1 MiB chunks
        big = tmp_path / "big.bin"
        big.write_bytes(payload)

        assert Database.compute_file_hash(big) == zlib.crc32(payload)


class TestItemsPendingEmbedding:
    def test_missing_embedding_is_pending(self, tmp_path):
        db = Database(tmp_path / "t.db")
        item_id = _item(db, "/a.png")

        assert db.items_pending_embedding("clip") == [(item_id, "/a.png")]
        db.close()

    def test_embedded_item_is_not_pending(self, tmp_path):
        db = Database(tmp_path / "t.db")
        item_id = _item(db, "/a.png")
        db.upsert_embedding(item_id, np.ones(4, dtype=np.float32), "clip")

        assert db.items_pending_embedding("clip") == []
        db.close()

    def test_different_model_is_pending(self, tmp_path):
        db = Database(tmp_path / "t.db")
        item_id = _item(db, "/a.png")
        db.upsert_embedding(item_id, np.ones(4, dtype=np.float32), "clip")

        assert db.items_pending_embedding("other") == [(item_id, "/a.png")]
        db.close()

    def test_force_returns_every_item(self, tmp_path):
        db = Database(tmp_path / "t.db")
        item_id = _item(db, "/a.png")
        db.upsert_embedding(item_id, np.ones(4, dtype=np.float32), "clip")

        assert db.items_pending_embedding("clip", force=True) == [(item_id, "/a.png")]
        db.close()

    def test_replacing_an_item_clears_its_embedding(self, tmp_path):
        db = Database(tmp_path / "t.db")
        first = _item(db, "/a.png", text="caption one")
        db.upsert_embedding(first, np.ones(4, dtype=np.float32), "clip")
        assert db.items_pending_embedding("clip") == []

        # A changed image is re-upserted under the same path, which replaces the row and
        # cascades the old embedding away, so the item becomes pending again.
        second = _item(db, "/a.png", text="caption two")
        assert second != first
        assert db.items_pending_embedding("clip") == [(second, "/a.png")]
        db.close()
