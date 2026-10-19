# Sources

A profile's documents come from one of two places:

- **`files`** (default): scan the profile's `paths.directories`. This is the original
  behaviour and needs no `[source]` section.
- **`database`**: read a list of file paths, and optionally per-file information, from an
  external SQLite database. The file search is skipped; corpus-atlas still reads and
  extracts the files themselves.

```toml
[profiles.papers.paths]
directories = ["~/papers"]        # the profile root, and the scan root for kind = "files"

[profiles.papers.source]
kind = "database"
db_path = "~/biblio/library.db"   # the external database, opened read-only
table = "papers"
path_field = "file_path"          # column holding each file's path
title_field = "title"             # optional; otherwise the extractor's title is used
paths = "relative"                # "absolute" (default) | "relative"
info_fields = ["authors", "year", "venue", "doi"]
```

## Keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `kind` | string | `"files"` | `"files"` or `"database"` |
| `db_path` | string | `""` | Path to the external SQLite database (required for `database`) |
| `table` | string | `""` | Table to read (required for `database`) |
| `path_field` | string | `""` | Column holding the file path (required for `database`) |
| `title_field` | string | `""` | Column to use as the document title, overriding the extractor |
| `paths` | string | `"absolute"` | How `path_field` values are interpreted |
| `info_fields` | list | `[]` | Columns to store as per-document metadata |

`db_path` and the entries of `paths.directories` go through `$VAR` / `~` expansion (see
[configuration.md](configuration.md)), so `$papers/assets/biblio.db` works if `$papers` is
set in the environment.

## Path resolution

| `paths` | `path_field` value |
|---|---|
| `"absolute"` | used as-is: `expanduser()` then `resolve()` |
| `"relative"` | joined with the profile root, then resolved |

The profile root is the single entry in `paths.directories`. `"relative"` therefore
requires exactly one directory; configuring several is a load-time error. An absolute
value in `path_field` is left alone even when `paths = "relative"`, so a mixed database
still works.

## Info fields

Every entry in `info_fields` is read and stored as JSON in the `items.metadata` column
(see [database.md](database.md)). `title_field` is removed from that metadata and stored
as the item's `title` instead. `NULL` values are omitted.

The metadata surfaces where a document is shown:

- the **map hover**, one line per field (up to six fields, values truncated), and
- `search`/`similar` `--json`, as a `metadata` object on each hit.

```bash
uv run corpus-atlas search "graph connectivity" --json -p papers
```

```json
[
  {
    "item_id": 3,
    "path": "/home/me/papers/graphs.md",
    "title": "Graph connectivity",
    "score": 0.71,
    "metadata": {"authors": "C. Scholar", "year": "2019"}
  }
]
```

## Guarantees and edge cases

- **The source database is opened read-only.** corpus-atlas connects with
  `file:...?mode=ro` and `PRAGMA query_only = ON`; it never writes to a database it does
  not own.
- **`patterns` still filters.** Rows whose path does not match `paths.patterns` are
  skipped, so a `*.pdf` profile stays `*.pdf`-only. `recursive` is ignored.
- **Rows with an empty or `NULL` path are skipped.**
- **Duplicate paths are de-duplicated, last row wins.** A one-to-many join in the source
  cannot store the same file twice.
- **Metadata is refreshed on re-extraction.** If a file's text is unchanged but a field
  changed in the source database, the stored metadata is updated without re-embedding.
- **Failures are explicit.** A missing database, table or column, or an invalid
  identifier, stops the run with a message naming the problem. `extract` prints how many
  documents were dropped by preprocessing and how many were stored.

## Validation

`table`, `path_field`, `title_field` and every `info_fields` entry must be a simple SQL
identifier (`^[A-Za-z_][A-Za-z0-9_]*$`). Anything else is rejected at load time rather
than reaching the database, so a typo cannot become a SQL error.

## Testing a source

```bash
uv run corpus-atlas profiles -p papers        # name, directories, resolved database
uv run corpus-atlas inspect FILE -p papers    # what one file contributes after preprocessing
uv run corpus-atlas extract -p papers         # reports stored and dropped counts
uv run corpus-atlas info -p papers            # row counts in corpus-atlas's own database
```
