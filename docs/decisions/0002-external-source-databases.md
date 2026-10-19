# 0002: External databases as a document source

Status: accepted

## Context

Profiles ([0001](0001-profiles-and-preprocessing.md)) let one install serve several
corpora, but every corpus still had to be discovered by scanning directories. A caller
that already maintains a catalogue of its files, such as a bibliography manager, would
have to duplicate that catalogue as a folder tree, and could not carry per-file
information (authors, year, venue) through to topics, search and the map.

The consumer is also not always Python: a host that embeds corpus-atlas cannot pass it a
callable, so anything it configures has to be data.

## Decision

Add a per-profile `[source]` section selecting where documents come from:

- `kind = "files"` (default): scan `paths.directories`. Unchanged behaviour.
- `kind = "database"`: read rows from an external SQLite database, with
  `db_path`, `table`, `path_field`, an optional `title_field`, and an `info_fields` list.
  `paths = "absolute" | "relative"` states how the path column is interpreted; relative
  values resolve against the profile root, which must be a single directory.

Per-file information from `info_fields` is stored as a JSON object in a new
`items.metadata` column and surfaced in the map hover and in `search`/`similar --json`.
The external database is opened read-only.

## Rationale

- It reuses a catalogue that already exists instead of asking the caller to mirror it as
  a directory tree, which is the whole point of a "files information database".
- Making the path convention explicit (`absolute` vs `relative`) removes an ambiguity that
  would otherwise be guessed per row; requiring exactly one root makes the resolution
  deterministic.
- JSON metadata rather than a column per field keeps the schema stable when the source
  adds a field.
- Reading only the file list, and extracting the files themselves, preserves extraction
  fidelity and keeps the source database untouched.
- Surfacing metadata in the hover and in retrieval output is where it is actually read,
  and costs nothing extra because the rows are already loaded.

## Alternatives considered

- **Directory scan only (status quo).** Rejected: cannot use an existing catalogue and
  cannot carry per-file information.
- **A manifest file (JSONL) exported by the host.** More decoupled (any language can write
  a file) but adds an export step and a second artefact to keep in sync. Not rejected,
  just deferred; it would be a third `kind`.
- **Reading document text from the source database too.** Rejected: PDF and HTML
  extraction quality is the reason corpus-atlas reads files itself.
- **One real column per `info_field`.** Rejected in favour of JSON: dynamic columns mean a
  schema migration whenever the source changes.
- **A stable `id_field` and an `items.external_id` column.** Rejected for now: the file
  path is the join key, and adding an id can be done later without breaking the config.
- **Trying several roots in order for relative paths.** Rejected: silently picking the
  first root that happens to exist hides mistakes; an explicit error is better.

## Consequences

- `metadata` is a JSON blob, so it is not directly queryable with plain SQL column
  predicates; SQLite's JSON1 functions are needed for that.
- `paths = "relative"` constrains the profile to exactly one directory.
- The source database is read-only, so corpus-atlas can never be the writer of record for
  a catalogue it reads.
- Metadata is refreshed even when the extracted text is unchanged, so a corrected field
  propagates without re-embedding; this is a `UPDATE` rather than a full re-insert.
- SQLite is the only supported engine, which matches both this project and its consumers.
