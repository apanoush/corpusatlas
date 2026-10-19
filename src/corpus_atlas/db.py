from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np


def _dump_metadata(metadata: dict | None) -> str | None:
    """Serialise document metadata for storage, or None when there is none."""
    if not metadata:
        return None
    return json.dumps(metadata, ensure_ascii=False, sort_keys=True)


def _load_metadata(raw: object) -> dict:
    """Parse stored metadata, tolerating NULL and malformed values."""
    if not raw or not isinstance(raw, str):
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


CREATE_ITEMS = """
CREATE TABLE IF NOT EXISTS items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path     TEXT    UNIQUE NOT NULL,
    file_type     TEXT    NOT NULL,
    content_hash  INTEGER NOT NULL,
    content_text  TEXT    NOT NULL,
    title         TEXT,
    metadata      TEXT,
    modified_at   REAL,
    extracted_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

CREATE_EMBEDDINGS = """
CREATE TABLE IF NOT EXISTS embeddings (
    item_id     INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    model       TEXT    NOT NULL,
    dimensions  INTEGER NOT NULL,
    embedding   BLOB    NOT NULL,
    computed_at TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

INSERT_ITEM = """
INSERT OR REPLACE INTO items
    (file_path, file_type, content_hash, content_text, title, metadata, modified_at, extracted_at)
VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
"""

SELECT_ITEM_BY_PATH = """
SELECT id, content_hash, content_text, title, file_type, metadata
FROM items WHERE file_path = ?
"""

UPSERT_EMBEDDING = """
INSERT OR REPLACE INTO embeddings
    (item_id, model, dimensions, embedding, computed_at)
VALUES (?, ?, ?, ?, datetime('now'))
"""

SELECT_EMBEDDING = """
SELECT model, dimensions, embedding FROM embeddings WHERE item_id = ?
"""

SELECT_ALL_EMBEDDINGS = """
SELECT e.item_id, e.model, e.dimensions, e.embedding, i.file_path, i.title, i.file_type
FROM embeddings e JOIN items i ON e.item_id = i.id
"""

SELECT_ALL_ITEMS = """
SELECT id, file_path, file_type, content_hash, content_text, title, modified_at
FROM items ORDER BY id
"""

COUNT_ITEMS = "SELECT COUNT(*) FROM items"
COUNT_EMBEDDINGS = "SELECT COUNT(*) FROM embeddings"

SELECT_ITEMS_PENDING_EMBEDDING = """
SELECT i.id, i.file_path
FROM items i
LEFT JOIN embeddings e ON e.item_id = i.id
WHERE e.item_id IS NULL OR e.model != ?
ORDER BY i.id
"""

SELECT_ALL_ITEM_IDS_PATHS = "SELECT id, file_path FROM items ORDER BY id"

MODEL_STATS = """
SELECT model, dimensions, COUNT(*) as cnt
FROM embeddings GROUP BY model, dimensions ORDER BY cnt DESC
"""


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._create_tables()
        return self._conn

    def _create_tables(self) -> None:
        self.conn.execute(CREATE_ITEMS)
        self.conn.execute(CREATE_EMBEDDINGS)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        existing = {row[1] for row in self.conn.execute("PRAGMA table_info(items)")}
        if "metadata" not in existing:
            self.conn.execute("ALTER TABLE items ADD COLUMN metadata TEXT")

    @staticmethod
    def compute_content_hash(content: str) -> int:
        return zlib.crc32(content.encode("utf-8"))

    @staticmethod
    def compute_file_hash(path: Path) -> int:
        """CRC32 over a file's bytes, for change detection when there is no text.

        Streamed in chunks so a large image is never read into memory whole. Image
        profiles use this in place of :meth:`compute_content_hash`, because their
        ``content_text`` is a derived caption rather than the file's own content.
        """
        checksum = 0
        with open(path, "rb") as handle:
            while chunk := handle.read(1024 * 1024):
                checksum = zlib.crc32(chunk, checksum)
        return checksum

    def upsert_item(
        self,
        file_path: str,
        file_type: str,
        content_text: str,
        title: str = "",
        metadata: dict | None = None,
        modified_at: float = 0.0,
    ) -> int:
        content_hash = self.compute_content_hash(content_text)
        self.conn.execute(
            INSERT_ITEM,
            (
                file_path,
                file_type,
                content_hash,
                content_text,
                title,
                _dump_metadata(metadata),
                modified_at,
            ),
        )
        self.conn.commit()
        row = self.conn.execute(SELECT_ITEM_BY_PATH, (file_path,)).fetchone()
        assert row is not None
        return row[0]

    def update_item_metadata(
        self, file_path: str, title: str, metadata: dict | None
    ) -> None:
        """Refresh title/metadata without touching the text or triggering re-embedding."""
        self.conn.execute(
            "UPDATE items SET title = ?, metadata = ? WHERE file_path = ?",
            (title, _dump_metadata(metadata), file_path),
        )
        self.conn.commit()

    def get_item(self, file_path: str) -> dict | None:
        row = self.conn.execute(SELECT_ITEM_BY_PATH, (file_path,)).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "content_hash": row[1],
            "content_text": row[2],
            "title": row[3],
            "file_type": row[4],
            "metadata": _load_metadata(row[5]),
        }

    def metadata_by_path(self) -> dict[str, dict]:
        """Return ``{file_path: metadata}`` for every item, for enriching outputs."""
        rows = self.conn.execute("SELECT file_path, metadata FROM items").fetchall()
        return {path: _load_metadata(raw) for path, raw in rows}

    def item_needs_reembedding(
        self, file_path: str, content_hash: int, model: str
    ) -> bool:
        """Return True if the item's embedding is missing or outdated."""
        item = self.get_item(file_path)
        if item is None:
            return True
        emb = self.conn.execute(SELECT_EMBEDDING, (item["id"],)).fetchone()
        if emb is None:
            return True
        existing_model = emb[0]
        if existing_model != model:
            return True
        if item["content_hash"] != content_hash:
            return True
        return False

    def items_pending_embedding(
        self, model: str, force: bool = False
    ) -> list[tuple[int, str]]:
        """Return ``(item_id, file_path)`` for items the given model must embed.

        An item is pending when it has no embedding row or its row was computed by a
        different model. ``force`` returns every item. This is the image-modality
        counterpart of the text path's hash comparison: it never reads ``content_text``,
        which for images is a caption rather than the file's own content.
        """
        if force:
            rows = self.conn.execute(SELECT_ALL_ITEM_IDS_PATHS).fetchall()
        else:
            rows = self.conn.execute(
                SELECT_ITEMS_PENDING_EMBEDDING, (model,)
            ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def upsert_embedding(
        self,
        item_id: int,
        embedding: np.ndarray,
        model: str,
    ) -> None:
        blob = embedding.astype(np.float32).tobytes()
        self.conn.execute(
            UPSERT_EMBEDDING,
            (item_id, model, embedding.shape[0], blob),
        )
        self.conn.commit()

    def load_all_embeddings(
        self, model: str | None = None
    ) -> tuple[list[str], list[int], list[np.ndarray], list[str], list[str]]:
        """Return (file_paths, item_ids, embeddings, titles, file_types)."""
        rows = self.conn.execute(SELECT_ALL_EMBEDDINGS).fetchall()
        paths: list[str] = []
        ids: list[int] = []
        vectors: list[np.ndarray] = []
        titles: list[str] = []
        types: list[str] = []
        for row in rows:
            row_model = row[1]
            if model is not None and row_model != model:
                continue
            dims = row[2]
            blob = row[3]
            vec = np.frombuffer(blob, dtype=np.float32).reshape(dims)
            paths.append(row[4])
            ids.append(row[0])
            vectors.append(vec)
            titles.append(row[5] or row[4])
            types.append(row[6])
        return paths, ids, vectors, titles, types

    def load_all_texts(self) -> tuple[list[str], list[str], list[str], list[str]]:
        """Return (file_paths, content_texts, titles, file_types)."""
        rows = self.conn.execute(SELECT_ALL_ITEMS).fetchall()
        paths: list[str] = []
        texts: list[str] = []
        titles: list[str] = []
        types: list[str] = []
        for row in rows:
            paths.append(row[1])
            texts.append(row[4])
            titles.append(row[5] or row[1])
            types.append(row[3])
        return paths, texts, titles, types

    def model_stats(self) -> list[dict]:
        rows = self.conn.execute(MODEL_STATS).fetchall()
        return [{"model": r[0], "dimensions": r[1], "count": r[2]} for r in rows]

    def item_count(self) -> int:
        row = self.conn.execute(COUNT_ITEMS).fetchone()
        assert row is not None
        return row[0]

    def embedding_count(self) -> int:
        row = self.conn.execute(COUNT_EMBEDDINGS).fetchone()
        assert row is not None
        return row[0]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
