# CLI reference

Entry point: `corpus-atlas` (installed by `uv sync`, defined in `pyproject.toml` as
`corpus_atlas.main:app`). During development, prefix every command with `uv run`.

```
corpus-atlas [OPTIONS] COMMAND [ARGS]...
```

Global options come from Typer itself: `--help`, `--install-completion`,
`--show-completion`.

| Command | Purpose |
|---|---|
| [`run`](#run) | Full pipeline: extract, embed, cluster, visualize |
| [`extract`](#extract) | Scan directories and store extracted text |
| [`embed`](#embed) | Compute embeddings for stored texts |
| [`topics`](#topics) | Cluster and print topic labels, optionally as JSON |
| [`words`](#words) | Print the top TF-IDF words per topic |
| [`visualize`](#visualize) | Produce the interactive 2D map |
| [`search`](#search) | Semantic search: rank the corpus against a query |
| [`similar`](#similar) | Find the documents nearest to a given document |
| [`info`](#info) | Database statistics and effective configuration |
| [`profiles`](#profiles) | List the profiles defined in the configuration file |
| [`inspect`](#inspect) | Show the text one file contributes after preprocessing |

Every command takes `-c/--config` pointing at the TOML file to load (when omitted, it is
auto-discovered: `$CORPUS_ATLAS_CONFIG`, then the platform config directory, then a
user-created `config.toml` in the current directory; see
[configuration.md](configuration.md)). Every command except `profiles` also takes
`-p/--profile` to select a named [profile](profiles.md). All other settings come from that
file.

## `run`

```
corpus-atlas run [OPTIONS]
```

Run the full pipeline: extract, embed, topics, visualize.

| Option | Type | Default | Description |
|---|---|---|---|
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |
| `-m, --model` | TEXT | *(from config)* | Override `embedding.model` |
| `-f, --force` | flag | off | Force re-extraction and re-embedding of all files |
| `--skip-llm` | flag | off | Skip LLM topic naming, use keywords only |

Exits with status 1 when no files match the configured patterns, or when no embeddings
exist and `--force` was not given.

```bash
uv run corpus-atlas run                       # warm cache, everything up to date
uv run corpus-atlas run --force               # recompute everything
uv run corpus-atlas run --skip-llm            # keyword-based labels only
uv run corpus-atlas run -m all-mpnet-base-v2  # different embedding model
```

## `extract`

```
corpus-atlas extract [OPTIONS]
```

Scan the profile's source, extract text from each file, apply
[preprocessing](preprocessing.md), and store the result. The source is the configured
`directories` by default, or an external [database](sources.md) when
`[source].kind = "database"`. Files whose processed text is unchanged (same CRC32 hash)
are skipped, but their title and metadata are refreshed. For an image profile
(`embedding.modality = "image"`) each file is captioned instead of extracted, and
unchanged files are detected by a hash of their bytes.

| Option | Type | Default | Description |
|---|---|---|---|
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |

Exits with status 1 when no files match. Prints `N new/updated, M unchanged`.

## `embed`

```
corpus-atlas embed [OPTIONS]
```

Compute embeddings for all extracted texts. Only items whose embedding is missing, was
produced by a different model, or whose content hash changed are embedded; the rest are
skipped.

| Option | Type | Default | Description |
|---|---|---|---|
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |
| `-m, --model` | TEXT | *(from config)* | Override `embedding.model` |
| `-f, --force` | flag | off | Force re-embedding of all items |

Exits with status 1 when the `items` table is empty (run `extract` first).

## `topics`

```
corpus-atlas topics [OPTIONS]
```

Cluster the stored embeddings and print one label per topic in a Rich table with its
size and top keywords.

| Option | Type | Default | Description |
|---|---|---|---|
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |
| `-m, --model` | TEXT | *(from config)* | Filter embeddings by model |
| `--skip-llm` | flag | off | Skip LLM topic naming |
| `-o, --output-json` | TEXT | *(none)* | Save topic info as JSON |

Exits with status 1 when no embeddings match the requested model.

### `--output-json` schema

A JSON array, one object per topic (including the outlier topic `-1`), in ascending
`topic_id` order:

```json
[
  {
    "topic_id": 0,
    "label": "Bayesian hierarchical models",
    "size": 84,
    "keywords": "bayesian model, hierarchical model, posterior distribution, mcmc"
  }
]
```

| Field | Type | Meaning |
|---|---|---|
| `topic_id` | int | Cluster id as assigned by HDBSCAN, `-1` for outliers |
| `label` | string | LLM-generated label, or the joined top keywords when the LLM is skipped |
| `size` | int | Number of documents in the topic |
| `keywords` | string | Comma-joined top TF-IDF terms (a string, not an array) |

When outliers exist, the array starts with an entry `{"topic_id": -1, "label":
"Outliers", "keywords": ""}` whose `size` is the outlier count. That entry is omitted
when no document was left unassigned.

This file is what `visualize --json-input` consumes, so it is the hand-off point for
editing labels by hand.

## `words`

```
corpus-atlas words [OPTIONS]
```

Print the most representative words per topic, ranked by per-cluster TF-IDF score.

| Option | Type | Default | Description |
|---|---|---|---|
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |
| `-m, --model` | TEXT | *(from config)* | Filter embeddings by model |
| `-t, --topic-id` | INTEGER | `-1` | Show words for one topic only |
| `-n, --top-n` | INTEGER | `10` | Number of top words to show per topic |
| `--skip-llm` | flag | off | Skip LLM topic naming |

`--topic-id` selects a single topic; any negative value (the default) prints all topics.
The values are TF-IDF *scores* whose magnitude depends on cluster size, so they are
comparable within a topic but not across topics.

## `visualize`

```
corpus-atlas visualize [OPTIONS]
```

Cluster the embeddings and write the interactive 2D map.

| Option | Type | Default | Description |
|---|---|---|---|
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |
| `-m, --model` | TEXT | *(from config)* | Filter embeddings by model |
| `-o, --output` | TEXT | *(from config)* | Override output HTML path |
| `--skip-llm` | flag | off | Skip LLM topic naming |
| `-j, --json-input` | TEXT | *(none)* | Load topic labels from a JSON file |

Exits with status 1 when no embeddings match the requested model.

### `--json-input`

The file must follow the `topics --output-json` schema. Labels found there take
precedence; topics absent from the file keep the label produced by the current run.

Note that clustering still runs: the option overrides *labels* only, not topic
assignments. Documents are grouped exactly as they would be without the flag.

```bash
uv run corpus-atlas topics -o topics.json
# edit topics.json labels
uv run corpus-atlas visualize -j topics.json
```

## `search`

```
corpus-atlas search QUERY [OPTIONS]
```

Embed a text query and rank the stored documents by cosine similarity. Read-only. See
[retrieval.md](retrieval.md) for the mechanics and limits.

| Option | Type | Default | Description |
|---|---|---|---|
| `QUERY` | argument | required | Text to search for |
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |
| `-m, --model` | TEXT | *(from config)* | Filter embeddings by model |
| `-k, --top-k` | INTEGER | `10` | Number of results to return |
| `--json` | flag | off | Emit JSON on stdout instead of a table |

Exits with status 1 when no embeddings exist for the requested model.

```bash
uv run corpus-atlas search "gradient descent convergence" -k 10
uv run corpus-atlas search "graph theory" -k 5 --json > hits.json
```

## `similar`

```
corpus-atlas similar PATH [OPTIONS]
```

Find the documents nearest to `PATH`, excluding `PATH` itself. The argument is resolved
to an absolute path and matched against `items.file_path`, so it must be a document that
has been extracted and embedded. Read-only.

| Option | Type | Default | Description |
|---|---|---|---|
| `PATH` | argument | required | Path of the reference document |
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |
| `-m, --model` | TEXT | *(from config)* | Filter embeddings by model |
| `-k, --top-k` | INTEGER | `5` | Number of results to return |
| `--json` | flag | off | Emit JSON on stdout instead of a table |

Exits with status 1 when the path is not in the embedding table, or when no embeddings
exist for the requested model.

```bash
uv run corpus-atlas similar "path/to/note.md" -k 5
uv run corpus-atlas similar "path/to/note.md" -k 5 --json
```

## `info`

```
corpus-atlas info [OPTIONS]
```

Print the database path, item and embedding counts, a per-model embedding table, and the
effective configuration. With `-p/--profile`, it also prints the active profile name.

| Option | Type | Default | Description |
|---|---|---|---|
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |

Read-only: it does not run any pipeline stage.

## `profiles`

```
corpus-atlas profiles [OPTIONS]
```

List the profiles defined in the configuration file, with each one's directories and
resolved database path.

| Option | Type | Default | Description |
|---|---|---|---|
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |

```bash
uv run corpus-atlas profiles
```

## `inspect`

```
corpus-atlas inspect FILE [OPTIONS]
```

Show the text one file contributes after extraction and preprocessing, without touching
the database. Use it to tune [preprocessing](preprocessing.md) rules, especially section
extraction, against real files. For an image profile it shows the caption instead of
extracted text.

| Option | Type | Default | Description |
|---|---|---|---|
| `FILE` | argument | required | File to extract and preprocess |
| `-c, --config` | TEXT | *(auto)* | Path to TOML config file; auto-discovered when omitted |
| `-p, --profile` | TEXT | *(from config)* | Configuration profile to use |

```bash
uv run corpus-atlas inspect ~/papers/smith2024.pdf -p papers
```

Prints the raw and processed character counts and the processed text, or reports that a
rule dropped the document.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Configuration error, source error, invalid preprocessing rule, missing `inspect` file, no matching files, no embeddings found, or empty `items` table (reported in red on stderr) |

## Typical workflows

```bash
# First run over a new corpus
uv run corpus-atlas run

# Add 20 documents, re-embed only those
uv run corpus-atlas extract
uv run corpus-atlas embed

# Try a coarser clustering without touching the cache
# (edit topic_modeling.min_topic_size in config.toml)
uv run corpus-atlas topics
uv run corpus-atlas words -t 3 -n 20

# Inspect and relabel, then rebuild the map
uv run corpus-atlas topics -o topics.json
uv run corpus-atlas visualize -j topics.json -o map.html

# Switch to a different embedding model
uv run corpus-atlas embed -m all-mpnet-base-v2
uv run corpus-atlas topics -m all-mpnet-base-v2
```

## Known rough edges

- `topics`, `words`, and `visualize` each re-run clustering before printing or drawing.
  There is no cached topic model, so a command only stays cheap because clustering is
  fast relative to embedding.
- `words` ranks terms by `TfidfVectorizer` scores over one concatenated document per
  cluster. The scores are comparable within a topic but not across topics, so the command
  prints them as ranks rather than magnitudes.
