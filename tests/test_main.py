"""Regression tests for the CLI orchestration helpers."""

from corpus_atlas.config import Config
from corpus_atlas.db import Database
from corpus_atlas.main import _run_extraction
from corpus_atlas.source import SourceDocument


def test_force_re_extracts_an_unchanged_file(tmp_path):
    """`run --force` must not short-circuit on the stored content hash."""
    note = tmp_path / "note.md"
    note.write_text("# Note\n\nBody text.", encoding="utf-8")

    config = Config()
    config.paths.db_path = str(tmp_path / "corpus.db")
    db = Database(config.db_path)
    documents = [SourceDocument(path=note)]

    assert _run_extraction(config, db, documents) == 1
    first = db.get_item(str(note))
    assert first is not None

    assert _run_extraction(config, db, documents) == 0
    unchanged = db.get_item(str(note))
    assert unchanged is not None
    assert unchanged["id"] == first["id"]

    assert _run_extraction(config, db, documents, force=True) == 1
    refreshed = db.get_item(str(note))
    assert refreshed is not None
    assert refreshed["id"] != first["id"]

    db.close()
