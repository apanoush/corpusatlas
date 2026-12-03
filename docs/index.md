# corpusatlas documentation

`corpusatlas` extracts text from a folder of documents, embeds each document with a
sentence-transformer, and then reuses those cached embeddings for several tasks: it
clusters them into topics, labels each topic, renders an interactive 2D map, and answers
semantic search and similarity queries.

## Pipeline at a glance

```
config.toml (top-level defaults) + profiles/<name>.toml (overrides)
    |
    v
[1] Discovery           scan the profile's directories, or read paths/metadata
    |                    from an external database (sources.md)
    v
[2] Text extraction     PDF -> pymupdf, HTML -> BeautifulSoup, MD -> frontmatter strip
    |                    image profiles: BLIP caption (see profiles.md)
    v
[3] Preprocessing       declarative steps from config (see preprocessing.md)
    |                    text: CRC32 of the processed text
    |                    image profiles: CRC32 of the file bytes
    v
[4] SQLite cache        skip unchanged documents, store text in the profile's DB
    |
    v
[5] Embedding           SentenceTransformer, L2-normalized float32 vectors
    |                    image profiles: CLIP image encoder
    |                    only new or changed documents are re-embedded
    v
[6] Topic modeling      HDBSCAN on the embeddings, TF-IDF keywords per cluster
    |                    local LLM turns keywords into a short label
    v
[7] Visualization       UMAP 2D projection -> Plotly -> the profile's map HTML

    [6] and [7] are consumers of [5]. The cached embeddings also answer
    `search` and `similar` directly, without re-clustering.
```

Steps 1-4 run on `extract` and `run`, and are cheap for unchanged files. Step 5 is the
first expensive step and is skipped entirely when the cache is warm.

## Documentation pages

| Page | What it covers |
|---|---|
| [architecture.md](architecture.md) | Modules, data flow, dependencies, design decisions and alternatives |
| [cli.md](cli.md) | Every command and flag, output formats, exit codes |
| [configuration.md](configuration.md) | Every `config.toml` key, defaults, and which key is consumed where |
| [profiles.md](profiles.md) | Named per-corpus overrides: folders, databases, maps, inline or as files |
| [sources.md](sources.md) | Where documents come from: directory scan or an external database |
| [preprocessing.md](preprocessing.md) | Declarative text cleanup rules applied before embedding |
| [database.md](database.md) | SQLite schema, caching and invalidation rules, maintenance |
| [topic-modeling.md](topic-modeling.md) | HDBSCAN, TF-IDF keywords, stopwords, LLM labeling, tuning |
| [retrieval.md](retrieval.md) | Semantic search and similarity over the same embeddings |
| [visualization.md](visualization.md) | UMAP projection, Plotly layout, colors, hover text and thumbnails |
| [decisions/](decisions/index.md) | Records of significant decisions, with alternatives |

## Repository layout

```
corpusatlas/
├── README.md                  # entry point
├── pyproject.toml             # package metadata, dependencies, CLI entry point
├── examples/config/           # split config example: defaults + profiles/
├── docs/                      # this documentation
├── src/corpus_atlas/          # the library
└── tests/                     # pytest suite
```

The default `corpus_atlas.db` and `topic_map.html` are build artifacts: delete them to
start from scratch. Profiles derive their own artifact names. The local corpus is
external, is supplied separately, and is only read.

Run the test suite with `uv run pytest`.

## Quick start

```bash
uv sync                                      # install dependencies
uv run corpusatlas init-config               # write the config template
uv run corpusatlas info                     # inspect DB and effective config
uv run corpusatlas run                      # full pipeline
uv run corpusatlas search "graph theory"    # semantic search, no re-clustering
```

Open `topic_map.html` in a browser when `run` finishes. See [cli.md](cli.md) for the
step-by-step variant (`extract` -> `embed` -> `topics` -> `visualize`).
