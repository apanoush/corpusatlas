# corpusatlas

Extract text from a folder of documents, compute sentence embeddings once, and reuse them
to cluster and label topics, browse an interactive 2D map, and answer semantic search and
similarity queries.

Built for academic and technical corpora: PDFs, HTML pages, and Markdown notes. 

## Install

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

This installs the CPU build of torch (the `torch-cpu` dependency group, a default group)
and the `corpusatlas` command.

For an NVIDIA GPU, install the CUDA build (CUDA 12.6) instead:

```bash
uv sync --no-default-groups --group dev --group torch-cuda
uv run --no-default-groups --group dev --group torch-cuda corpusatlas run
```

Or make it the default on your machine by changing `default-groups` in `pyproject.toml`
to `["dev", "torch-cuda"]` and running `uv sync`. Then set `device = "cuda"` (or
`"mps"` on Apple silicon) in `config.toml`. See
[docs/configuration.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/configuration.md#using-a-gpu) for details.

## Quick start

```bash
# 1. Create a config from the example and point it at your documents
cp examples/config/config.toml config.toml
#    edit [paths].directories

# 2. Run the whole pipeline. Pass -c so a personal config cannot shadow this one.
uv run corpusatlas run -c config.toml

# 3. Open the map
xdg-open topic_map.html
```

To watch each stage separately:

```bash
uv run corpusatlas extract     # files -> corpus_atlas.db
uv run corpusatlas embed       # texts -> vectors (cached)
uv run corpusatlas topics      # cluster and label
uv run corpusatlas words -n 20 # inspect a topic's keywords
uv run corpusatlas search "graph theory" # semantic search over the corpus
uv run corpusatlas similar "path/to/note.md" # nearest documents
uv run corpusatlas info        # DB stats + effective config
```

Subsequent runs only re-embed documents whose extracted text changed (CRC32 comparison).

## Commands

| Command | What it does |
|---|---|
| `run` | extract, embed, cluster, visualize |
| `extract` | scan directories, extract text, store in the DB |
| `embed` | compute embeddings for stored texts |
| `topics` | cluster and print topic labels |
| `words` | top TF-IDF words per topic |
| `visualize` | write the interactive 2D map |
| `search` | semantic search: rank the corpus against a query |
| `similar` | documents nearest to a given document |
| `info` | database statistics and effective configuration |
| `profiles` | list configured profiles |
| `inspect` | show the text one file contributes after preprocessing |

Full flag reference in [docs/cli.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/cli.md).

## Configuration

Everything is configured through a TOML file. When `-c/--config` is omitted it is
auto-discovered: `$CORPUSATLAS_CONFIG`, then `~/.config/corpusatlas/config.toml`, then
a user-created `config.toml` in the current directory. The repository ships a runnable
split example in `examples/config/`. Every key is optional and falls back to a default,
and `$VAR` / `~` in paths are expanded. Named profiles for several corpora can be
declared inline under `[profiles.<name>]` or as `<name>.toml` files in a `profiles/`
directory next to the config. See [docs/configuration.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/configuration.md) for the
complete reference, and run `uv run corpusatlas info` to see the values in effect.

### Image corpora

A profile can embed pictures instead of text. Setting `embedding.modality = "image"` makes
`extract` caption each image and `embed` store CLIP image vectors, while topic keywords
and labels come from the captions. Search becomes cross-modal: a text query (French or
English) retrieves the images nearest to it. See
[docs/profiles.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/profiles.md#image-profiles) for the `art_references` example.

## Documentation

| Page | |
|---|---|
| [docs/index.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/index.md) | overview and pipeline diagram |
| [docs/architecture.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/architecture.md) | modules, data flow, design decisions and alternatives |
| [docs/cli.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/cli.md) | command and flag reference |
| [docs/configuration.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/configuration.md) | every `config.toml` key |
| [docs/profiles.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/profiles.md) | named per-corpus overrides, inline or as files |
| [docs/sources.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/sources.md) | directory scan or an external file-information database |
| [docs/preprocessing.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/preprocessing.md) | declarative cleanup rules applied before embedding |
| [docs/database.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/database.md) | SQLite schema, caching, invalidation, maintenance |
| [docs/topic-modeling.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/topic-modeling.md) | HDBSCAN, keywords, stopwords, LLM labels, tuning |
| [docs/retrieval.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/retrieval.md) | semantic search and similarity over the same embeddings |
| [docs/visualization.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/visualization.md) | UMAP projection and the Plotly figure |

## Project layout

```
src/corpus_atlas/      the library: config, db, source, extractor, preprocess,
                       captioner, embedder, topic_modeler, retrieval, visualize,
                       thumbnails, and the main.py CLI
examples/config/       split configuration example (defaults + profiles/)
docs/                   documentation
tests/                 pytest suite for config, DB, preprocessing, sources,
                       retrieval, topic modeling, thumbnails, startup, visualization
```

Run the test suite with `uv run pytest`.

## How it works

The pipeline caches aggressively so that reruns are cheap:

1. Each file is extracted to plain text and hashed (CRC32 over the text, not the bytes).
   Unchanged hashes are skipped.
2. Only new or changed documents are embedded with a `SentenceTransformer` and stored as
   float32 blobs in SQLite.
3. HDBSCAN clusters the embedding matrix; a per-cluster TF-IDF over unigrams and bigrams
   yields keywords; a local 0.5B-parameter instruction model turns those keywords into a
   3-7 word label.
4. UMAP projects the same embeddings to 2D and Plotly renders the map.
5. `search` and `similar` reuse the same embeddings for cosine-similarity retrieval, with
   no extra pass over the corpus.

Only the first two steps write anything. Topic modeling, the map, and retrieval are all
read-only consumers of the cache, so the tool is cheap to extend: one embedding pass
serves every feature. See [docs/architecture.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/architecture.md) for the trade-offs.

## License

`corpusatlas` is licensed under the [GNU Affero General Public License v3.0 only](https://github.com/apanoush/corpus-atlas/blob/main/LICENSE)
(SPDX: `AGPL-3.0-only`). This follows from `PyMuPDF`, a runtime dependency that is dual
licensed AGPL-3.0 or commercially, so the combined work cannot be offered under a more
permissive license.
