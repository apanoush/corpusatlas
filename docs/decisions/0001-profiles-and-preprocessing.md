# 0001: Profiles and declarative preprocessing

Status: accepted

## Context

The tool had one flat configuration: one set of directories, one database, one text
representation per document. Two needs pushed against that:

1. Serving several unrelated corpora (papers, notes, reports) from the same install, each
   with its own folder, database and map, without sharing cache state.
2. Cleaning text per corpus before embedding, for example reducing a paper to its
   abstract so the 256-word-piece truncation of `all-MiniLM-L6-v2` does not reduce every
   paper to its opening section.

A third constraint comes from integration: the tool is a Python program, but a consuming
application (a bibliography manager in Rust) cannot hand it a Python callable. Anything
the host must configure has to be expressible as data.

## Decision

1. **Profiles as configuration.** Named overrides under `[profiles.<name>]` in the single
   `config.toml`, deep-merged over the top-level sections. Selected with `-p/--profile` or
   `default_profile`. A profile that does not set `paths.db_path` or
   `visualization.output` gets values derived from the base by inserting the profile name
   before the extension (`corpus_atlas.db` to `corpus_atlas_papers.db`).
2. **Declarative preprocessing.** An ordered list of steps under `[preprocess]`, with
   optional per-extension overrides under `[preprocess.by_type]`. Applied between
   extraction and the content hash. Ops: `strip_frontmatter`, `take_section`, `drop_to_end`,
   `regex_replace`, `truncate`.

## Rationale

- One file keeps the whole setup reviewable and version-controlled, and deep merge lets a
  profile change only what it needs while inheriting the embedding model and clustering
  parameters.
- Deriving the database and map names removes the single most likely mistake, two profiles
  silently sharing one database and mixing two corpora into one set of topics.
- Declarative rules are portable (a non-Python host can generate them), testable as pure
  functions over strings, and validated once at startup rather than per document.
- Hashing the processed text rather than the raw text keeps the cache correct when a rule
  changes: the affected items are re-extracted and re-embedded instead of silently reusing
  stale vectors.

## Alternatives considered

- **Multiple config files with the existing `-c` flag.** Gives folder and database
  isolation but no shared defaults and no named selection, and no natural home for
  per-corpus rules. Rejected as the primary mechanism; still fully supported, and what the
  profiles layer compiles down to.
- **A Python hook (`module:function`).** More powerful for layout-aware abstract
  extraction and bibliography parsing, but requires the caller to ship Python code and
  cannot be driven from a Rust host. Deferred, not rejected; the op list can grow or gain
  a hook later without changing the config shape.
- **One database with a profile column.** Avoids duplicating embeddings when a file appears
  in two profiles, but couples every query to a profile filter and makes accidental
  cross-corpus contamination easier. Rejected.
- **Chunking instead of section extraction.** A more general answer to truncation, but a
  larger change that alters what clustering sees. Left for a separate decision.

## Consequences

- A file listed under two profiles is extracted and embedded twice. Accepted as the price
  of cache isolation.
- `take_section` is a regex heuristic over lossily extracted text. This makes the `inspect`
  command necessary for tuning, and `on_missing = "drop"` the escape hatch for documents
  where the section cannot be found.
- Extending the op set is additive: new ops are a new branch in `preprocess.py` and a new
  row in `doc/preprocessing.md`, with no change to the configuration shape.

## Later additions

`keep_abstract` was added after this decision as a purpose-built form of section
extraction for papers. It recognizes English and French abstract headings, defaults to
dropping documents with no abstract, and reuses the same config shape. See
[preprocessing.md](../preprocessing.md) for the op and its options.
