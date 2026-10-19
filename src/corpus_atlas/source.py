"""Document discovery: from the filesystem or from an external "files information" DB.

A profile's documents come either from scanning its directories (``source.kind =
"files"``, the default) or from rows of an external SQLite database (``source.kind =
"database"``). Both are normalised to :class:`SourceDocument`, so the extraction stage
does not care where the paths came from.

The external database is opened read-only: corpus-atlas must never write to a database it
does not own.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from corpus_atlas.config import IDENTIFIER_RE, Config, expand_path


class SourceError(ValueError):
    """Raised when a configured document source cannot be read."""


@dataclass(frozen=True)
class SourceDocument:
    """One document to extract: its path plus any metadata the source provides."""

    path: Path
    title: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


def iter_documents(
    config: Config, warn: Callable[[str], None] | None = None
) -> Iterator[SourceDocument]:
    """Yield documents for the active profile, from its filesystem or its source DB."""
    if config.source.kind == "database":
        yield from _iter_database(config)
    else:
        yield from _iter_files(config, warn or (lambda _message: None))


def _iter_files(
    config: Config, warn: Callable[[str], None]
) -> Iterator[SourceDocument]:
    """Walk the profile's directories, as before the database source existed."""
    directories = config.expanded_directories
    patterns = config.paths.patterns
    recursive = config.paths.recursive

    files: list[Path] = []
    seen: set[str] = set()

    for directory in directories:
        if not directory.exists(follow_symlinks=True):
            warn(f"directory not found: {directory}")
            continue
        if recursive:
            for root, _dirs, filenames in directory.walk(follow_symlinks=True):
                for filename in filenames:
                    filepath = (directory / root / filename).resolve()
                    if not filepath.is_file():
                        continue
                    if any(filepath.match(pattern) for pattern in patterns):
                        resolved = str(filepath)
                        if resolved not in seen:
                            seen.add(resolved)
                            files.append(filepath)
        else:
            for pattern in patterns:
                for path in directory.glob(pattern):
                    resolved_path = path.resolve()
                    if resolved_path.is_file():
                        resolved = str(resolved_path)
                        if resolved not in seen:
                            seen.add(resolved)
                            files.append(resolved_path)

    for file_path in sorted(files):
        yield SourceDocument(path=file_path)


def _iter_database(config: Config) -> Iterator[SourceDocument]:
    """Read documents from an external SQLite database of file information."""
    source = config.source
    db_file = expand_path(source.db_path).resolve()
    if not db_file.is_file():
        raise SourceError(f"source database not found: {db_file}")

    root = _profile_root(config) if source.paths == "relative" else None

    extras: list[str] = []
    for column in ([source.title_field] if source.title_field else []) + list(
        source.info_fields
    ):
        if column and column not in extras:
            extras.append(column)
    columns = [source.path_field, *extras]
    query = (
        f"SELECT {', '.join(_quote(c) for c in columns)} FROM {_quote(source.table)}"
    )

    try:
        connection = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise SourceError(f"cannot open source database {db_file}: {exc}") from exc

    patterns = config.paths.patterns
    documents: dict[str, SourceDocument] = {}
    try:
        connection.execute("PRAGMA query_only = ON")
        try:
            rows = connection.execute(query).fetchall()
        except sqlite3.Error as exc:
            raise SourceError(
                f"cannot read {source.table!r} from {db_file}: {exc}"
            ) from exc
    finally:
        connection.close()

    for row in rows:
        raw_path = row[0]
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue

        path = _resolve_path(raw_path, root)
        if patterns and not any(path.match(pattern) for pattern in patterns):
            continue

        values = dict(zip(extras, row[1:], strict=False))
        title = (
            str(values.pop(source.title_field, "") or "") if source.title_field else ""
        )
        metadata = {key_: value for key_, value in values.items() if value is not None}
        # De-duplicate by resolved path, last row wins, so a one-to-many join in the
        # source cannot store the same file twice.
        documents[str(path)] = SourceDocument(path=path, title=title, metadata=metadata)

    yield from documents.values()


def _profile_root(config: Config) -> Path:
    """The single directory relative source paths are anchored to."""
    directories = config.expanded_directories
    if len(directories) != 1:
        raise SourceError(
            "source.paths = 'relative' needs exactly one directory to resolve against, "
            f"but {len(directories)} are configured"
        )
    return directories[0]


def _resolve_path(value: str, root: Path | None) -> Path:
    path = Path(value).expanduser()
    if root is not None:
        path = root / path
    return path.resolve()


def _quote(identifier: str) -> str:
    """Quote a validated SQL identifier, refusing anything that is not one."""
    if not IDENTIFIER_RE.match(identifier):
        raise SourceError(f"invalid SQL identifier: {identifier!r}")
    return f'"{identifier}"'
