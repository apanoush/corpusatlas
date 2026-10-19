# Database

`corpus-atlas` caches everything it can in a single SQLite file so that repeated runs
only pay for what changed. The schema is created by the tool itself on first use; no
external tables are required.

Path: `paths.db_path` in `config.toml` (default `corpus_atlas.db`), resolved with
`expand_path()` (environment variables and `~`) and `resolve()`. Inspect the live values
with `corpus-atlas info`.

## Schema

Created by `_create_tables()` in `src/corpus_atlas/db.py` with
`CREATE TABLE IF NOT EXISTS`, so an existing file is left untouched.

```sql
CREATE TABLE IF NOT EXISTS items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path     TEXT    UNIQUE NOT NULL,
    file_type     TEXT    NOT NULL,      -- 'pdf', 'html', 'md', ...
    content_hash  INTEGER NOT NULL,      -- CRC32 of the processed text
    content_text  TEXT    NOT NULL,
    title         TEXT,
    metadata      TEXT,                  -- JSON object of source info fields
    modified_at   REAL,                  -- file mtime at extraction time
    extracted_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS embeddings (
    item_id     INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    model       TEXT    NOT NULL,        -- e.g. 'all-MiniLM-L6-v2'
    dimensions  INTEGER NOT NULL,        -- e.g. 384
    embedding   BLOB    NOT NULL,        -- float32 bytes, little-endian
    computed_at TEXT    NOT NULL DEFAULT (datetime('now'))
);
```

Two tables, deliberately:

- `items` holds the processed text, keyed by absolute file path. It is the source of the
  documents fed to clustering. `metadata` is a JSON object holding the `info_fields` a
  [database source](sources.md) provided, or `NULL` for a filesystem source.
- `embeddings` holds one vector per item, keyed by `item_id`, stored as raw float32
  bytes and reshaped on read using the `dimensions` column.

### Migrations

`CREATE TABLE IF NOT EXISTS` leaves an existing table alone, so columns added later are
applied by `Database._migrate()`, which reads `PRAGMA table_info(items)` and issues an
`ALTER TABLE items ADD COLUMN` for anything missing. Opening an older database therefore
upgrades it in place; the `metadata` column was the first such migration.

### Connection pragmas

Set once per connection in `Database.conn`:

| Pragma | Value | Why |
|---|---|---|
| `journal_mode` | `WAL` | readers do not block the writer; survives concurrent reads |
| `foreign_keys` | `ON` | required for `ON DELETE CASCADE` to take effect (SQLite defaults to off) |

The connection is lazy: opening a `Database` does not touch the file until the first
query, at which point the tables are created.

## Caching and invalidation

### Text extraction

The extraction loop in `main.py` decides per file:

```
text, title = extract_text(file_path)
text = preprocess(text, extension)   # None means "drop this document"
if text is empty            -> skip (counted as unchanged)
hash = crc32(text)
if stored hash == hash      -> skip (unchanged)
else                        -> INSERT OR REPLACE the item
```

For image profiles, `extract_text` is replaced by the captioner, an empty caption is
kept, and `hash` is a streamed CRC32 of the file bytes rather than the caption.

For text profiles the hash is computed over the **processed text** (after preprocessing,
not the raw extracted text and not the file bytes). Consequences:

- Touching a file without changing its content does not trigger a re-write.
- Any change that alters the extracted text (edit, re-render, different extractor
  output) or the [preprocessing rules](preprocessing.md) does.
- Editing a rule therefore re-extracts and re-embeds the affected documents rather than
  reusing vectors computed from text the rule has since changed.
- `modified_at` is recorded for information only; it takes no part in invalidation.
- When the text is unchanged but the [source](sources.md) provided new `title`/metadata,
  the row is updated in place (no re-embedding), so corrected bibliographic fields are
  never stale.

Duplicate text in two different files is not deduplicated: the key is `file_path`, so
each path gets its own row.

### Embeddings

`Database.item_needs_reembedding(file_path, content_hash, model)` returns `True` when
any of these hold:

1. no `items` row for that path;
2. no `embeddings` row for that item;
3. the stored embedding's `model` differs from the requested model;
4. the stored `content_hash` differs from the current one.

Otherwise the vector is reused. `embed --force` bypasses the check for every item.

### What is not cached

Topic assignments. Clustering runs on every `topics`, `words`, and `visualize`
invocation and is discarded at the end of the command. See
[architecture.md](architecture.md#6-topic-assignments-are-recomputed-not-stored) for the
rationale.

## Invalidation side effects worth knowing

**Updating an item resets its embedding.** `upsert_item()` uses `INSERT OR REPLACE`.
Because `file_path` is `UNIQUE`, a replace deletes the old row and inserts a new one with
a fresh `id`, and the `ON DELETE CASCADE` on `embeddings` drops the stale vector. The
next `embed` recomputes it. This is the intended behaviour: content changed, so the old
vector is wrong. No manual cleanup is needed.

**Deleted files are never pruned.** If a document is removed from the corpus, its
`items` and `embeddings` rows stay and keep participating in clustering. Remove them by
hand:

```bash
sqlite3 corpus_atlas.db "DELETE FROM items WHERE file_path NOT LIKE '/new/corpus/%';"
```

or delete the whole file to rebuild from scratch.

**Switching embedding models overwrites rather than accumulates.** `embeddings.item_id`
is the primary key, so a document holds exactly one vector. Running
`embed -m <other-model>` rewrites every row for that model. During a partially completed
switch the table can briefly contain two models, which is what `info`'s per-model table
shows; once the run finishes only the new model remains. A request for the old model via
`--model` then loads nothing.

## Loading

| Method | Returns | Notes |
|---|---|---|
| `load_all_texts()` | `(file_paths, content_texts, titles, file_types)` | ordered by `items.id` |
| `load_all_embeddings(model=None)` | `(file_paths, item_ids, vectors, titles, file_types)` | filters on `model`; vectors reshaped from float32 blobs |
| `get_item(file_path)` | dict or `None` | single row, used to rebuild docs alongside embeddings |
| `model_stats()` | list of `{model, dimensions, count}` | powers the `info` table |
| `item_count()` / `embedding_count()` | int | row counts |

`load_all_embeddings()` has no explicit `ORDER BY`; rows come back in table order, which
in practice is ascending `item_id` because that is the primary key. Documents and vectors
are always returned as matched pairs, so the alignment feeding clustering and the map is
consistent.

## Maintenance

```bash
uv run corpus-atlas info                 # counts, models, effective config

# Full reset: drop the cache and rebuild
trash-put corpus_atlas.db                # or: rm corpus_atlas.db

# Force a complete re-extraction and re-embedding, keeping the file
uv run corpus-atlas run --force

# Compact after bulk deletions
sqlite3 corpus_atlas.db "VACUUM;"
```

A `.db-wal` and `.db-shm` file appear while the tool runs; they are part of WAL mode and
disappear once the connection closes cleanly.

## Size

About 6 kB per document, dominated by `content_text`. Embeddings contribute
384 x 4 bytes = 1.5 kB per document. The exact size depends on the corpus and profile;
the database is generated and gitignored.

## Known defects

- `load_all_texts()` returns `content_hash` in its `file_types` slot instead of
  `file_type` (the query selects `id, file_path, file_type, content_hash, ...` but the
  unpacker indexes `row[3]`). The only current caller discards the value, so nothing
  breaks today, but the method should not be relied on for file types until fixed.
