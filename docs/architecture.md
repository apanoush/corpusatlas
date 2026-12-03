# Architecture

High-level architecture of `corpusatlas`: how the modules fit together, what each stage
does, and why it was built this way.

## Pipeline stages

```
config.toml
    |
    v
+-----------------------------------------------------------------+
| File discovery                                                  |
| iter_documents() in source.py: walk directories or read an      |
| external database; dedupe by resolved path, then sort.          |
+-----------------------------------------------------------------+
    |
    v
+-----------------------------------------------------------------+
| Text extraction                                                 |
| extract_text(): PDF -> pymupdf, HTML -> BeautifulSoup,          |
| MD -> frontmatter strip, other -> raw UTF-8.                    |
| Image profiles: captioned with BLIP instead (captioner.py).     |
| Returns (text, title).                                          |
+-----------------------------------------------------------------+
    | CRC32(text)
    v
+-----------------------------------------------------------------+
| SQLite cache check                                              |
| items table: file_path, content_hash, content_text, title.      |
| Skip when the hash matches the stored row.                      |
+-----------------------------------------------------------------+
    | new or changed items only
    v
+-----------------------------------------------------------------+
| Embedder                                                        |
| SentenceTransformer (all-MiniLM-L6-v2, 384-dim by default).     |
| Batched encode, L2-normalized, float32.                         |
| Image profiles: CLIP image encoder (embed_images).              |
| embeddings table: item_id, model, dimensions, blob.             |
+-----------------------------------------------------------------+
    |
    v
+-----------------------------------------------------------------+
| Topic modeling                                                  |
| HDBSCAN(embeddings) -> cluster ids.                             |
| TfidfVectorizer(ngram_range=(1,2)) per cluster -> keywords.     |
| Optional local LLM -> short label per topic.                    |
+-----------------------------------------------------------------+
    |
    v
+-----------------------------------------------------------------+
| Visualization                                                   |
| UMAP (2-d) on the same embeddings -> Plotly scatter.            |
| Points colored by topic, centroid annotations, hover text.      |
| Output: topic_map.html.                                         |
+-----------------------------------------------------------------+
```

## Module map

All modules live in `src/corpus_atlas/`.

| Module | Responsibility | Key symbols |
|---|---|---|
| `main.py` | Typer CLI, the 11 commands, orchestration | `app`, `run`, `extract`, `embed`, `topics`, `words`, `visualize`, `search`, `similar`, `info`, `profiles`, `inspect`, `_collect_documents`, `_run_extraction`, `_run_embedding`, `_load_retrieval_matrix`, `_emit_hits` |
| `config.py` | TOML loading into nested dataclasses, profile discovery and merging | `Config`, `PathsConfig`, `EmbeddingConfig`, `CaptioningConfig`, `TopicModelingConfig`, `LLMConfig`, `VisualizationConfig`, `PreprocessConfig`, `SourceConfig`, `load_config`, `list_profiles`, `profiles_directory`, `ConfigError` |
| `preprocess.py` | Declarative text cleanup between extraction and embedding | `build_preprocessor`, `compile_steps`, `run_steps`, `PreprocessError` |
| `source.py` | Document discovery from the filesystem or an external SQLite DB | `SourceDocument`, `iter_documents`, `SourceError` |
| `db.py` | SQLite schema, upserts, cache queries | `Database`, `compute_content_hash`, `item_needs_reembedding`, `load_all_embeddings`, `load_all_texts` |
| `extractor.py` | Format-specific text extraction | `extract_text`, `extract_pdf`, `extract_html`, `extract_markdown`, `_strip_frontmatter` |
| `captioner.py` | Image captioning (image-modality profiles) | `Captioner`, `CAPTION_MAX_NEW_TOKENS` |
| `embedder.py` | SentenceTransformer wrapper | `Embedder.load`, `Embedder.embed`, `Embedder.embed_images`, `Embedder.dimensions` |
| `thumbnails.py` | Embedded image previews for the hover card | `thumbnail_data_uri`, `thumbnails_for_paths`, `is_image`, `IMAGE_SUFFIXES` |
| `topic_modeler.py` | Clustering, keywords, labeling | `run_topic_modeling`, `_cluster_keywords`, `_label_with_llm`, `_clean_label`, `_fallback_label`, `_build_stopwords`, `_words`, `FRENCH_STOPWORDS`, `LATEX_STOPWORDS`, `LABEL_SYSTEM_PROMPT`, `LABEL_MAX_NEW_TOKENS` |
| `retrieval.py` | Semantic search and similarity | `Hit`, `cosine_scores`, `top_k`, `rank` |
| `visualize.py` | UMAP projection and Plotly figure | `build_visualization`, `_build_figure`, `render_html`, `_generate_colors` |
| `viz_template.py` | HTML/CSS/JS shell for the map page | `TEMPLATE` |

Unit tests live in `tests/` and cover configuration, the database cache, preprocessing,
sources, retrieval, topic modeling, thumbnails, startup, and visualization. They exercise
pure helpers and degenerate inputs, not the models themselves, so the suite runs without
downloading or loading any weights.

### Data flow between modules

`main.py` is the only module that orchestrates the pipeline; everything else is
independent of the CLI. Most support modules are leaves or depend only on `config.py`:

```
main.py --> config.py, db.py, source.py, retrieval.py
        --> extractor.py, preprocess.py, embedder.py, captioner.py
        --> topic_modeler.py, visualize.py

preprocess.py --> config.py, extractor.py
source.py     --> config.py
config.py     --> thumbnails.py
visualize.py  --> config.py, thumbnails.py, viz_template.py
```

`topic_modeler.py` and `visualize.py` receive plain arrays and dicts (`embeddings`,
`docs`, `topics`, `topic_labels`) and never touch the database, so both can be driven
from a JSON file or a test fixture without a DB present.

## Control flow per command

| Command | Stages executed |
|---|---|
| `run` | discovery, extraction, preprocessing, embedding, topic modeling, visualization |
| `extract` | discovery, extraction, preprocessing |
| `embed` | embedding (reads `items`, writes `embeddings`) |
| `topics` | topic modeling (reads `items` + `embeddings`) |
| `words` | topic modeling (same as `topics`, different rendering) |
| `visualize` | topic modeling, visualization |
| `search` | retrieval (reads `embeddings`, embeds the query) |
| `similar` | retrieval (reads `embeddings`, no model load) |
| `info` | none (DB counts + effective config) |
| `profiles` | none (reads the config file) |
| `inspect` | extraction, preprocessing (one file, nothing stored) |

Note that `topics`, `words`, and `visualize` all re-run clustering from scratch: topic
assignments are not persisted. Clustering is fast relative to embedding, but it does mean
identical parameters are required to reproduce identical topic ids across commands. UMAP
randomness is fixed through configuration (`umap_random_state = 42`), and HDBSCAN is
deterministic for a fixed input order and parameters, so runs are reproducible as long as
the corpus and parameters do not change.

## Database schema

```sql
CREATE TABLE items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path     TEXT    UNIQUE NOT NULL,
    file_type     TEXT    NOT NULL,      -- 'pdf', 'html', 'md', ...
    content_hash  INTEGER NOT NULL,      -- CRC32 of processed text (images: file bytes)
    content_text  TEXT    NOT NULL,      -- extracted text (images: caption)
    title         TEXT,
    metadata      TEXT,                  -- JSON object of source info fields
    modified_at   REAL,                  -- file mtime
    extracted_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE embeddings (
    item_id     INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    model       TEXT    NOT NULL,        -- e.g. 'all-MiniLM-L6-v2'
    dimensions  INTEGER NOT NULL,        -- e.g. 384
    embedding   BLOB    NOT NULL,        -- float32 bytes
    computed_at TEXT    NOT NULL DEFAULT (datetime('now'))
);
```

Full details, including the caching and invalidation rules, in
[database.md](database.md).

## Dependencies

| Package | Purpose |
|---|---|
| `sentence-transformers` | embedding model inference (text and, via `[image]`, CLIP images) |
| `torchvision` + `Pillow` | image decoding and preprocessing for CLIP/BLIP (the `image` extra) |
| `hdbscan` | clustering of the embedding vectors |
| `scikit-learn` | `TfidfVectorizer` and its English stopword list |
| `umap-learn` | 2D projection for the map |
| `transformers` + `torch` | local text-generation model for topic labels |
| `pymupdf` | PDF text extraction |
| `beautifulsoup4` + `lxml` | HTML text extraction |
| `typer` + `rich` | CLI and terminal output |
| `plotly` | interactive HTML figure |
| `numpy` | vector operations |
| `platformdirs` | platform-specific configuration directory |

`torch` and `torchvision` are installed from PyTorch's own indexes (dedicated
`[[tool.uv.index]]` entries), selected by dependency group: `torch-cpu` is a default group
so `uv sync` installs the CPU build, and `torch-cuda` installs the CUDA build. See
[0005](decisions/0005-gpu-torch.md).

The image stack is an optional extra rather than a base dependency: `pip install
corpusatlas[image]` adds `torchvision` and the BLIP/CLIP code paths, while a text-only
install skips them. An image profile run without the extra exits with an install hint
instead of an `ImportError` from inside transformers.

## Key design decisions and alternatives

### 1. Self-contained SQLite database

The tool creates its own `items` and `embeddings` tables rather than reading an existing
notes table. The upstream project this code grew out of required a pre-existing `NOTES`
table, which tied it to one particular note store. Owning the schema means any folder of
PDFs, HTML pages, or Markdown files can be used as input.

Trade-off: the corpus text is duplicated in the SQLite file, so the DB grows with the
corpus (about 6 kB per document; a few thousand documents produce a database in the low
tens of MB). This is accepted for the sake of a single self-contained artifact.

### 2. HDBSCAN directly on the raw embeddings

`run_topic_modeling()` calls `HDBSCAN.fit_predict(embeddings)` on the 384-dimensional
vectors, with no dimensionality reduction first. An earlier revision of this project used
BERTopic, which reduces to 5 UMAP dimensions before clustering and then derives keywords
through its internal c-TF-IDF and KeyBERTInspired representation models.

BERTopic was dropped because:

- the pre-computed embedding cache made BERTopic's main convenience (its internal
  embedding pipeline) redundant anyway;
- BERTopic brought a large dependency subtree for what ended up being a thin wrapper
  around UMAP, HDBSCAN, and TF-IDF;
- doing the three steps explicitly keeps the keyword and labeling stages inspectable and
  overridable, for example `visualize --json-input` replacing labels.

Trade-off: HDBSCAN uses `metric="euclidean"` on 384-dimensional normalized vectors, where
cosine distance is usually the better choice for sentence embeddings. With L2-normalized
vectors the two rankings are close but not identical. If clustering quality becomes a
problem, the fix is to reduce dimensions or switch the metric rather than to reintroduce
BERTopic. See [topic-modeling.md](topic-modeling.md) for the tuning levers.

### 3. CRC32 content hashing for change detection

`Database.compute_content_hash()` is `zlib.crc32(text.encode("utf-8"))`. For text
profiles the hash covers the *processed text*, not the file bytes, so a re-extraction
that produces identical text is detected as unchanged even if the file was touched. Image
profiles use `compute_file_hash()` instead, a streamed CRC32 over the file bytes, because
their stored text is a derived caption rather than the content itself.

CRC32 has collisions, so a hash match can in principle hide a change. For a corpus of a
few thousand documents the collision probability is negligible, and the speed
(`zlib.crc32` in C) beats stronger hashes for what is a cache-invalidation check, not a
security check.

### 4. Local small LLM for topic naming

Labels come from a HuggingFace `text-generation` pipeline running locally, currently
`Qwen/Qwen2.5-0.5B-Instruct`. A 0.5B model is enough for turning 4-10 keywords into a
3-7 word phrase, runs on CPU in about 2.7 s per topic, and costs nothing.

The prompt is passed as a message list rather than a string so the pipeline applies the
model's chat template. This matters more than the choice of model: an instruction-tuned
model fed a bare prompt continues the prompt in its own voice, which produced labels like
`"[vertex, edge, vertex, edge, path, path spanning]"` or an echoed question with an
`Answer:` suffix. Passing `GenerationConfig(max_new_tokens=24, do_sample=False)` as a
config object instead of as keyword arguments keeps transformers from printing a
deprecation warning per topic. Replies are cleaned to a single short line, and anything
empty, over-long, or unparseable falls back to the keyword join, so labeling can never
abort a run.

Alternatives considered:

- **Encoder-decoder models** (Flan-T5 and friends): the previous design nominally
  supported them, but `pipeline("text-generation")` does not accept
  `T5ForConditionalGeneration`, so with `google/flan-t5-base` the pipeline returned an
  empty string for every topic and this transformers build exposes no
  `text2text-generation` task. They would need a separate `AutoModelForSeq2SeqLM` path.
- **A larger instruct model**: better phrasing, but 8-10x the latency per topic for a
  task where the input is a keyword list.
- **A hosted API**: better quality still, but adds credentials, cost, and a network
  dependency to a tool that otherwise runs offline.
- **No LLM**: `--skip-llm` or an empty `llm.model_name` falls back to joining the top
  four TF-IDF keywords, which is the documented fallback when generation fails.

### 5. A separate UMAP for the map

Clustering no longer uses UMAP at all, so the visualization UMAP is simply the only one:
`build_visualization()` fits a fresh 2D UMAP on the same embedding matrix with
`random_state` fixed for reproducibility. Keeping it separate from clustering means the
map layout can be re-run, re-styled, or re-projected without touching topic assignments.

### 6. Topic assignments are recomputed, not stored

Clustering results live in memory for the duration of one command. Storing them would
mean invalidating them whenever a document, an embedding, or a clustering parameter
changes, which is exactly the set of things the embedding cache already tracks by hash.
Recomputing keeps a single source of truth (`items` + `embeddings`) and one less table to
keep consistent.

### 7. Degenerate inputs return an empty result instead of raising

`run_topic_modeling()` handles three inputs that would otherwise abort the command: a
corpus with no more points than `min_samples` (HDBSCAN's KD-tree query needs
`min_samples + 1` points), a corpus where HDBSCAN assigns every document to `-1`, and
clusters whose text is entirely stopwords or numbers (scikit-learn raises `empty
vocabulary` for `TfidfVectorizer.fit_transform`).

The alternative was to let the caller detect and report each case. Keeping the handling
inside the function means `run`, `topics`, `words`, and `visualize` all inherit it, and
the contract stays simple: the function always returns three objects, and an
unclusterable corpus yields an all-outlier result with no topics. The cost is that a
misconfigured `min_topic_size` now silently produces zero topics instead of a visible
error, which is why the tuning guidance in
[topic-modeling.md](topic-modeling.md#tuning) recommends checking `corpusatlas topics`
after a parameter change.

### 8. One embedding cache, many consumers

The `items` + `embeddings` tables are the only place documents, text, and vectors live.
Topic modeling, visualization, and retrieval are all read-only consumers of that cache;
none of them owns a private index or a copy of the vectors.

This is what makes the tool cheap to extend: adding search meant adding pure functions
over the same matrix (`retrieval.py`) plus two commands, with no migration, no second
embedding pass, and no coupling to the clustering stage. It is also why changing
`embedding.model` invalidates clustering and retrieval together and costs exactly one
re-embed.

The cost is a single representation serving different needs. Clustering prefers a model
that captures broad topical structure; retrieval prefers one tuned for query-to-passage
matching, and the schema stores exactly one vector per document
because `embeddings.item_id` is the primary key. If those needs diverge, the schema
changes to `PRIMARY KEY (item_id, model)` so per-task vectors can coexist; see
[retrieval.md](retrieval.md) for the retrieval-specific limits.

### 9. Heavy dependencies are imported lazily

The CLI is the process boundary, and importing it used to pull in the whole native stack:
`main.py` imported every submodule at module level, and those imported `torch`,
`transformers`, `umap` (which pulls in numba), `hdbscan`, and `pymupdf` eagerly. That cost
12.4 s before any command did anything, so `corpusatlas similar` spent 12 s to do 0.14 s
of work.

The fix keeps the import graph shallow: `main.py` imports only the light modules
`config`, `db`, `retrieval`, and `source` at module level, and the embedder, extractor,
topic modeler, and visualizer are imported inside the functions that use them. Each of
those modules also moves its own heavy import down to the point of use
(`sentence_transformers` into `Embedder.model`,
`umap` and `plotly` into `build_visualization`, `transformers` into `_label_with_llm`,
`fitz` into `extract_pdf`).

```python
# inside a command, not at the top of main.py
from corpus_atlas.topic_modeler import _build_stopwords, run_topic_modeling
```

Measured effect:

| Command | Before | After |
|---|---|---|
| `import corpus_atlas.main` | 12.4 s | 0.2 s |
| `info`, `similar`, `extract` | ~12 s | ~0.3 s |
| `topics --skip-llm` | ~12 s | ~6 s |
| `search`, `embed`, `run` | ~12 s | unchanged (they genuinely need the model) |

The trade-off is that imports are scattered instead of collected at the top of the file,
which is unusual for a library but standard for a CLI where cold start is user-visible.
`tests/test_startup.py` imports the package in a fresh interpreter and fails if any heavy
module reappears in it, so the property is guarded rather than merely documented.
