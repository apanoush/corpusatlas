# corpusatlas

Extract text from a folder of documents, compute sentence embeddings once, and reuse them
to cluster and label topics, browse an interactive 2D map, and answer semantic search and
similarity queries.

Built for academic and technical corpora: PDFs, HTML pages, and Markdown notes. 

## Install

Requires Python 3.12+.

```bash
pip install corpusatlas
# or, to keep it out of a project environment:
uv tool install corpusatlas
```

Then write a starting configuration (`~/.config/corpusatlas/config.toml` on Linux) and
point `[paths].directories` at your documents:

```bash
corpusatlas init-config
```

Image corpora (BLIP captions and CLIP vectors for a folder of pictures) need the optional
image stack:

```bash
pip install "corpusatlas[image]"
```

On Linux, PyPI's `torch` wheel is the CUDA build and pulls several gigabytes of NVIDIA
libraries even on a machine without a GPU. Install the CPU build first to avoid that:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install corpusatlas
```

### Development install

In a checkout, `uv sync` installs the CPU build of torch and torchvision (the `torch-cpu`
dependency group, a default group), which also enables image corpora, and the
`corpusatlas` command:

```bash
uv sync
uv run corpusatlas --help
```

For an NVIDIA GPU, install the CUDA build (CUDA 12.6) instead:

```bash
uv sync --no-default-groups --group dev --group torch-cuda
```

Or make it the default on your machine by changing `default-groups` in `pyproject.toml`
to `["dev", "torch-cuda"]` and running `uv sync`. Then set `device = "cuda"` (or
`"mps"` on Apple silicon) in `config.toml`. See
[docs/configuration.md](https://github.com/apanoush/corpus-atlas/blob/main/docs/configuration.md#using-a-gpu) for details.

## Quick start

```bash
# 1. Write a config and point [paths].directories at your documents
corpusatlas init-config

# 2. Run the whole pipeline
corpusatlas run

# 3. Open the map
xdg-open topic_map.html
```

The config is auto-discovered, so no flag is needed. Pass `-c path/to/config.toml` to use
another file, which also keeps a personal config from shadowing a project-local one.

To watch each stage separately:

```bash
corpusatlas extract       # files -> corpus_atlas.db
corpusatlas embed         # texts -> vectors (cached)
corpusatlas topics        # cluster and label
corpusatlas words -n 20   # inspect a topic's keywords
corpusatlas search "graph theory"  # semantic search over the corpus
corpusatlas similar "path/to/note.md"  # nearest documents
corpusatlas info          # DB stats + effective config
```

Subsequent runs only re-embed documents whose extracted text changed (CRC32 comparison).
In a checkout, prefix the commands with `uv run`.

### Model downloads

Weights are fetched from the Hugging Face Hub on first use and cached. Set `HF_HOME` to
relocate the cache or to point at a pre-populated one, which is what an offline machine
needs.

| Stage | Model | Download |
|---|---|---|
| text embeddings | `all-MiniLM-L6-v2` | 91 MB |
| topic labels | `Qwen/Qwen2.5-0.5B-Instruct` | 988 MB |
| image captions (image corpora) | `Salesforce/blip-image-captioning-base` | 990 MB |
| image vectors (image corpora) | `clip-ViT-B-32` | 605 MB |
| image queries (image corpora) | `clip-ViT-B-32-multilingual-v1` | 541 MB |

Pass `--skip-llm` to `run`, `topics` or `visualize` to keep keyword-based labels and skip
the label model download entirely.

## Commands

| Command | What it does |
|---|---|
| `run` | extract, embed, cluster, visualize |
| `init-config` | write a commented configuration file |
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
complete reference, and run `corpusatlas info` to see the values in effect.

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
| [CHANGELOG.md](https://github.com/apanoush/corpus-atlas/blob/main/CHANGELOG.md) | release notes |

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
