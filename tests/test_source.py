"""Unit tests for document discovery from the filesystem and an external database."""

import sqlite3
from pathlib import Path

import pytest

from corpus_atlas.config import load_config
from corpus_atlas.source import SourceError, iter_documents


def _config(tmp_path: Path, body: str):
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")
    return load_config(path)


def _make_db(db_path: Path, rows: list[tuple], table: str = "papers") -> None:
    columns = ("file_path", "title", "authors", "year")
    definitions = ", ".join(f"{column} TEXT" for column in columns)
    placeholders = ", ".join("?" for _ in columns)
    connection = sqlite3.connect(db_path)
    connection.execute(f"CREATE TABLE {table} ({definitions})")
    connection.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
    connection.commit()
    connection.close()


DATABASE_BODY = """
[paths]
directories = ["{root}"]

[source]
kind = "database"
db_path = "{db}"
table = "papers"
path_field = "file_path"
title_field = "title"
paths = "{mode}"
info_fields = ["authors", "year"]
"""


class TestFilesSource:
    def test_walks_directories_with_patterns(self, tmp_path):
        root = tmp_path / "docs"
        root.mkdir()
        (root / "a.md").write_text("a")
        (root / "b.md").write_text("b")
        (root / "c.txt").write_text("c")
        config = _config(
            tmp_path, f'[paths]\ndirectories = ["{root}"]\npatterns = ["*.md"]\n'
        )

        documents = list(iter_documents(config))

        assert {d.path.name for d in documents} == {"a.md", "b.md"}
        assert all(d.metadata == {} and d.title == "" for d in documents)

    def test_warns_when_directory_is_missing(self, tmp_path):
        config = _config(
            tmp_path, f'[paths]\ndirectories = ["{tmp_path / "missing"}"]\n'
        )
        warnings: list[str] = []

        documents = list(iter_documents(config, warn=warnings.append))

        assert documents == []
        assert any("directory not found" in message for message in warnings)


class TestDatabaseSource:
    def test_reads_rows_title_and_metadata(self, tmp_path):
        db = tmp_path / "biblio.db"
        _make_db(db, [("/papers/a.pdf", "Alpha", "A. Author", "2020")])
        root = tmp_path / "papers"
        root.mkdir()
        config = _config(
            tmp_path, DATABASE_BODY.format(root=root, db=db, mode="absolute")
        )

        documents = list(iter_documents(config))

        assert len(documents) == 1
        assert documents[0].path == Path("/papers/a.pdf").resolve()
        assert documents[0].title == "Alpha"
        assert documents[0].metadata == {"authors": "A. Author", "year": "2020"}

    def test_resolves_relative_paths_against_the_profile_root(self, tmp_path):
        root = tmp_path / "papers"
        root.mkdir()
        db = tmp_path / "biblio.db"
        _make_db(db, [("sub/a.pdf", "Alpha", "A", "2020")])
        config = _config(
            tmp_path, DATABASE_BODY.format(root=root, db=db, mode="relative")
        )

        documents = list(iter_documents(config))

        assert documents[0].path == (root / "sub/a.pdf").resolve()

    def test_absolute_paths_are_not_prefixed(self, tmp_path):
        root = tmp_path / "papers"
        root.mkdir()
        db = tmp_path / "biblio.db"
        _make_db(db, [("/elsewhere/a.pdf", "Alpha", "A", "2020")])
        config = _config(
            tmp_path, DATABASE_BODY.format(root=root, db=db, mode="relative")
        )

        documents = list(iter_documents(config))

        assert documents[0].path == Path("/elsewhere/a.pdf").resolve()

    def test_skips_empty_paths_and_deduplicates(self, tmp_path):
        db = tmp_path / "biblio.db"
        _make_db(
            db,
            [
                ("/p/a.pdf", "A", "", ""),
                ("", "Empty", "", ""),
                (None, "Null", "", ""),
                ("/p/a.pdf", "A duplicate", "", ""),
            ],
        )
        root = tmp_path / "papers"
        root.mkdir()
        config = _config(
            tmp_path, DATABASE_BODY.format(root=root, db=db, mode="absolute")
        )

        documents = list(iter_documents(config))

        assert len(documents) == 1
        assert documents[0].title == "A duplicate"  # last row wins

    def test_filters_by_pattern(self, tmp_path):
        db = tmp_path / "biblio.db"
        _make_db(db, [("/p/a.pdf", "A", "", ""), ("/p/b.md", "B", "", "")])
        root = tmp_path / "papers"
        root.mkdir()
        body = f"""
[paths]
directories = ["{root}"]
patterns = ["*.pdf"]

[source]
kind = "database"
db_path = "{db}"
table = "papers"
path_field = "file_path"
paths = "absolute"
"""
        config = _config(tmp_path, body)

        documents = list(iter_documents(config))

        assert [d.path.name for d in documents] == ["a.pdf"]

    def test_omits_null_metadata_values(self, tmp_path):
        db = tmp_path / "biblio.db"
        _make_db(db, [("/p/a.pdf", "A", None, "2020")])
        root = tmp_path / "papers"
        root.mkdir()
        config = _config(
            tmp_path, DATABASE_BODY.format(root=root, db=db, mode="absolute")
        )

        documents = list(iter_documents(config))

        assert documents[0].metadata == {"year": "2020"}

    def test_expands_environment_variables_in_db_path(self, tmp_path, monkeypatch):
        db = tmp_path / "biblio.db"
        _make_db(db, [("/p/book.pdf", "Book", "", "")])
        monkeypatch.setenv("CA_SRC_DIR", str(tmp_path))
        body = """
[paths]
directories = ["/p"]

[source]
kind = "database"
db_path = "$CA_SRC_DIR/biblio.db"
table = "papers"
path_field = "file_path"
paths = "absolute"
"""
        config = _config(tmp_path, body)

        documents = list(iter_documents(config))

        assert [d.path for d in documents] == [Path("/p/book.pdf").resolve()]

    def test_missing_database_raises(self, tmp_path):
        root = tmp_path / "papers"
        root.mkdir()
        config = _config(
            tmp_path,
            DATABASE_BODY.format(root=root, db=tmp_path / "nope.db", mode="absolute"),
        )

        with pytest.raises(SourceError, match="not found"):
            list(iter_documents(config))

    def test_missing_table_raises(self, tmp_path):
        db = tmp_path / "biblio.db"
        _make_db(db, [], table="other")
        root = tmp_path / "papers"
        root.mkdir()
        config = _config(
            tmp_path, DATABASE_BODY.format(root=root, db=db, mode="absolute")
        )

        with pytest.raises(SourceError, match="cannot read"):
            list(iter_documents(config))
