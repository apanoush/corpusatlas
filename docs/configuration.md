# Configuration

Settings live in a TOML file, mapped onto nested dataclasses by `load_config()` in
`src/corpus_atlas/config.py`. A named [profile](profiles.md) can be selected with
`-p/--profile`, which deep-merges the profile over the top-level sections. Profiles are
declared inline under `[profiles.<name>]` or as `<name>.toml` files in a profiles
directory.

## Finding the configuration file

The file is located in this order, first match winning:

| Order | Source |
|---|---|
| 1 | `-c/--config PATH` |
| 2 | `$CORPUSATLAS_CONFIG` |
| 3 | the platform config directory, `user_config_dir("corpusatlas")/config.toml` (`platformdirs`) |
| 4 | a user-created `config.toml` in the current directory (`corpusatlas init-config` writes one) |
| 5 | otherwise an error listing the locations searched |

On Linux, step 3 is `$XDG_CONFIG_HOME/corpusatlas/config.toml`, usually
`~/.config/corpusatlas/config.toml`. Note the precedence is deliberate: a personal
config in the platform directory wins over a project-local `config.toml`. To use the
local file on purpose, pass `-c config.toml`. `corpusatlas init-config` writes the
commented template to the platform path, or to the path given as its argument.

## Rules

- **Missing keys fall back to their default.** Each key is looked up independently with
  `_nested_get(..., default=...)`, so a partial file, a missing section, or an empty file
  all work.
- **Paths are expanded.** `db_path`, `directories`, `source.db_path` and
  `visualization.output` go through `$VAR` / `${VAR}` expansion and `~` expansion, then
  `resolve()`. The counterpart of Rust's `shellexpand`.
- **A missing file is an error.** `load_config()` opens the path directly and raises if it
  does not exist; when no file is discovered at all, the error lists the locations tried.
- **Unknown keys are ignored.** There is no schema validation, so a typo silently leaves
  the default in place. Run `corpusatlas info` to see the effective values.
- **CLI flags win over the file** for `embedding.model` (`-m`) and the visualization
  output path (`-o`).
- **Profile merges are deep, per key; lists replace.** An unknown profile is an error
  that lists the available names.
- **Profiles come from two places.** Inline `[profiles.<name>]` tables, and `<name>.toml`
  files in the profiles directory (see `profiles_dir`). The filename stem is the profile
  name; a name declared in both places is an error rather than a silent precedence.

## Reference

### `[paths]`

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `directories` | list of strings | `["."]` | `iter_documents()` in `source.py`, via `Config.expanded_directories` |
| `patterns` | list of strings | `["*.pdf", "*.html", "*.md"]` | `_iter_files()`, matched with `Path.match()` against the resolved path |
| `recursive` | bool | `true` | `_iter_files()`: `directory.walk()` when true, `directory.glob()` per pattern otherwise |
| `db_path` | string | `"corpus_atlas.db"` | `Database.__init__()` via `Config.db_path` |

`directories` may point anywhere readable, including symlinks; symlinks are followed
(`follow_symlinks=True`). Files are deduplicated by resolved path, so overlapping
directories do not produce double entries.

### `[embedding]`

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `model` | string | `"all-MiniLM-L6-v2"` | `Embedder(model_name=...)`, and the `model` filter when loading embeddings |
| `batch_size` | int | `32` | `_run_embedding()`: outer batching of pending items and the `encode()` batch size |
| `device` | string | `"cpu"` | `Embedder(device=...)`, passed straight to `SentenceTransformer` |
| `modality` | string | `"text"` | `"text"` or `"image"`; selects the extraction, hashing, and embedding path |
| `text_model` | string | `""` | Text encoder for `search` queries when `modality = "image"` |

`device` accepts whatever `sentence-transformers` accepts: `"cpu"`, `"cuda"`,
`"cuda:1"`, `"mps"`. The default `uv sync` installs the CPU build of torch (the
`torch-cpu` dependency group); install the CUDA build with the `torch-cuda` group before
`"cuda"` will work. See [Using a GPU](#using-a-gpu).

`model` doubles as the cache key: embeddings stored under a different model name are
ignored when loading and are recomputed when embedding. See
[database.md](database.md#caching-and-invalidation).

`modality = "image"` switches the profile to pictures: `extract` captions each file (see
[`[captioning]`](#captioning)), `model` is used as a CLIP image encoder, and the file
bytes are hashed instead of text. When `text_model` is left empty it defaults to
`sentence-transformers/clip-ViT-B-32-multilingual-v1`, the text tower aligned to
`clip-ViT-B-32`, which `search` uses to embed the query against the image vectors. See
[profiles.md](profiles.md#image-profiles).

### `[captioning]`

Captioner used only by image profiles, to turn an image into the `content_text` that the
keyword and label stages read. Ignored for text profiles.

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `model` | string | `"Salesforce/blip-image-captioning-base"` | `Captioner(model_name=...)` during `extract` and `inspect` |
| `device` | string | `"cpu"` | device the captioning model is moved to |

The caption is English (BLIP). It does not affect the image vectors or `search`; it only
supplies the text for TF-IDF keywords and LLM labels. The model is loaded through the
`transformers` model classes rather than a `pipeline` task, because transformers 5 removed
the `image-to-text` pipeline.

### `[topic_modeling]`

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `min_topic_size` | int | `5` | `HDBSCAN(min_cluster_size=...)` |
| `min_samples` | int | `1` | `HDBSCAN(min_samples=...)` |
| `cluster_selection_method` | string | `"eom"` | `HDBSCAN(cluster_selection_method=...)`, `"eom"` or `"leaf"` |
| `n_neighbors` | int | `15` | visualization UMAP `n_neighbors` |
| `n_components` | int | `5` | **not used by the pipeline** |
| `umap_metric` | string | `"cosine"` | visualization UMAP `metric` |
| `umap_random_state` | int | `42` | visualization UMAP `random_state` |
| `extra_stopwords` | list of strings | `[]` | `_build_stopwords(extra=...)`, lower-cased before merging |

`n_components` is a leftover from the earlier BERTopic design, where it set the UMAP
output dimension fed to HDBSCAN. Clustering now runs on the raw embeddings, so this key
is only echoed back by `corpusatlas info` and otherwise has no effect. It is kept for
now rather than silently removed from existing config files.

`umap_metric`, `umap_random_state`, and `n_neighbors` configure the *visualization*
projection only, not clustering; see
[visualization.md](visualization.md). Tuning guidance for the HDBSCAN keys is in
[topic-modeling.md](topic-modeling.md#tuning).

### `[llm]`

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `provider` | string | `"huggingface"` | **not used by the pipeline** |
| `model_name` | string | `"Qwen/Qwen2.5-0.5B-Instruct"` | `run_topic_modeling(llm_model_name=...)` |
| `device` | string | `"cpu"` | mapped to a `transformers` pipeline device |
| `cache_dir` | string | `""` | `pipeline(cache_dir=...)`, empty string means "not set" |

Setting `model_name = ""` disables labeling entirely; labels become the top four
keywords joined by spaces. `--skip-llm` does the same for one run without editing the
file.

The default model is an instruction-tuned model invoked with its chat template; see
[topic-modeling.md](topic-modeling.md#4-labeling). Encoder-decoder models such as
`google/flan-t5-base` cannot be substituted in, because
`pipeline("text-generation")` does not support `T5ForConditionalGeneration` and this
transformers build registers no `text2text-generation` task. The labeling call is
wrapped so that a model that fails to load or generate falls back to keyword labels and
logs a warning instead of aborting the run.

`provider` is decorative: only the HuggingFace `text-generation` pipeline is
implemented, regardless of its value. It appears in `corpusatlas info` and nothing
else.

`device` is mapped at `topic_modeler.py`: `"cpu"` becomes transformers' `-1` sentinel, and
any other value (`"cuda"`, `"cuda:1"`, `"mps"`) is passed through to the pipeline
unchanged.

`cache_dir` is passed through as `cache_dir or None`, so `""` means "use the
transformers default cache", not "disable caching".

### `[visualization]`

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `output` | string | `"topic_map.html"` | `build_visualization(output_path=...)`, expanded and resolved |
| `min_label_size` | int | `15` | `build_visualization(min_label_size=...)`: minimum topic size before a centroid label is drawn |
| `thumbnails` | bool | `true` | `build_visualization(thumbnails=...)`: embed a preview of each image document so its hover card shows a thumbnail |
| `thumbnail_size` | int | `160` | `build_visualization(thumbnail_size=...)`: longest edge, in pixels, of an embedded thumbnail |

The page fills the browser window, so there is no width or height setting. The UMAP
`min_dist` value (`0.1`) is hard-coded in `build_visualization()` and is not
configurable.

`thumbnails` only affects corpora that contain image files (an image profile, or any
corpus whose files are images); a text-only corpus is unchanged. Thumbnails are embedded
in the page as base64 WebP data URIs, keeping the map self-contained (see
[visualization.md](visualization.md)).

### `[preprocess]`

Declarative text cleanup applied between extraction and embedding. See
[preprocessing.md](preprocessing.md) for the ops and examples.

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `steps` | list of tables | `[]` | `build_preprocessor()`, applied to every document |
| `by_type` | table of extension to list | `{}` | `build_preprocessor()`, overrides `steps` for that extension |

### `[profiles.<name>]`

Named overrides for a distinct corpus. Top-level sections are the shared defaults; a
profile deep-merges over them and wins. A profile is declared inline under
`[profiles.<name>]` or as a file in the profiles directory. See [profiles.md](profiles.md).

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `default_profile` (top level, not under `[profiles]`) | string | `""` | profile used when `-p/--profile` is absent |
| `profiles_dir` (top level) | string | `""` | directory of `<name>.toml` profile files; `""` means `profiles/` next to the configuration file |

`profiles_dir` may be relative (resolved against the configuration file's directory) or
absolute, and `$VAR` / `~` are expanded. A missing directory is not an error. A split
example (defaults plus `profiles/`) is in `examples/config/`.

Any section may appear inside a profile. `paths.db_path` and `visualization.output` are
derived from the base values when a profile omits them, so profiles never share a
database or a map.

### `[source]`

Where a profile's documents come from. See [sources.md](sources.md).

| Key | Type | Default | Consumed by |
|---|---|---|---|
| `kind` | string | `"files"` | `iter_documents()`: `"files"` scans directories, `"database"` reads an external SQLite DB |
| `db_path` | string | `""` | path of the external database, opened read-only |
| `table` | string | `""` | table to read |
| `path_field` | string | `""` | column holding the file path |
| `title_field` | string | `""` | optional column used as the document title |
| `paths` | string | `"absolute"` | `"absolute"` or `"relative"`; relative resolves against the single `paths.directories` entry |
| `info_fields` | list | `[]` | columns stored as per-document metadata |

`kind = "database"` requires `db_path`, `table` and `path_field`; the SQL identifiers are
validated. With the default `kind = "files"` the section is not needed at all.

## Using a GPU

torch is installed from a dependency group, so the CPU and CUDA builds do not collide in
the lockfile:

- `torch-cpu` is a default group, so plain `uv sync` and `uv run` install the CPU build on
  every platform.
- `torch-cuda` installs the CUDA 12.6 build instead (Linux and Windows only; PyTorch
  publishes no CUDA build for macOS).

Install and run on an NVIDIA machine:

```bash
uv sync --no-default-groups --group dev --group torch-cuda
uv run --no-default-groups --group dev --group torch-cuda corpusatlas run -p art_references
```

To make CUDA your default, change `default-groups` in `pyproject.toml` and re-sync:

```toml
[tool.uv]
default-groups = ["dev", "torch-cuda"]
```

Then point the models at the device in `config.toml`:

```toml
[embedding]
device = "cuda"

[captioning]
device = "cuda"

[llm]
device = "cuda"
```

`"mps"` works for `[embedding]` and `[captioning]` on Apple silicon. For `[llm]`, MPS
support depends on the installed torch build, so `device = "cpu"` there is the safe
choice.

To change the CUDA version, edit the `pytorch-cu126` index URL and the two
`pytorch-cu126` entries in `[tool.uv.sources]` (for example `/cu128`). Note that
`uv sync --no-default-groups` is exact: it removes groups you did not select, so a GPU
environment is a per-environment choice. The CPU and CUDA forks may resolve to slightly
different torch versions; that affects numeric reproducibility across backends at most,
not the pipeline.

## Complete example

```toml
# Used when -p/--profile is not given.
default_profile = "papers"

[paths]
# Every folder to scan. Relative paths resolve from the process working directory.
directories = ["data"]
# Glob patterns matched against the resolved file path.
patterns = ["*.pdf", "*.html", "*.md"]
# Walk subdirectories instead of only the top level.
recursive = true
# Where the cache lives. Created on first use.
db_path = "corpus_atlas.db"

[embedding]
# HuggingFace model id. Changing it invalidates cached vectors.
model = "all-MiniLM-L6-v2"
# Documents per batch.
batch_size = 32
# "cpu", "cuda", or "mps".
device = "cpu"
# "text" (default) or "image"; see profiles.md for image profiles.
modality = "text"
# Text encoder aligned to `model` for image profiles (search queries).
text_model = ""

[captioning]
# Used only by image profiles to turn an image into `content_text`.
model = "Salesforce/blip-image-captioning-base"
device = "cpu"

[topic_modeling]
# Minimum documents for a cluster. Larger = fewer, broader topics.
min_topic_size = 5
# HDBSCAN min_samples. Larger = more conservative, more outliers.
min_samples = 1
# "eom" favors larger clusters, "leaf" yields more, finer ones.
cluster_selection_method = "eom"
# Visualization projection only.
n_neighbors = 15
umap_metric = "cosine"
umap_random_state = 42
# Leftover from the BERTopic design; currently unused.
n_components = 5
# Merged into the stopword set used for TF-IDF keywords (lower-cased).
extra_stopwords = ["figure", "table", "section"]

[llm]
# Only "huggingface" is implemented.
provider = "huggingface"
# Empty string disables labeling and uses keywords as labels.
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# "cpu", "cuda", "cuda:1", or "mps".
device = "cpu"
# Empty string uses the default transformers cache.
cache_dir = ""

[visualization]
output = "topic_map.html"
# Only draw a centroid label for topics with at least this many documents.
min_label_size = 15
# Embed image thumbnails in the map so hover cards can show them.
thumbnails = true
# Longest edge of an embedded thumbnail, in pixels.
thumbnail_size = 160

[preprocess]
# Steps run in order for every document. See preprocessing.md.
steps = [
  { op = "strip_frontmatter" },
  { op = "regex_replace", pattern = "\\s+", replacement = " " },
]

[profiles.papers.paths]
directories = ["~/papers"]
patterns = ["*.pdf"]
# db_path and visualization.output are derived when omitted:
#   corpus_atlas_papers.db and topic_map_papers.html

# Read the file list from a bibliography database instead of scanning directories.
[profiles.papers.source]
kind = "database"
db_path = "~/biblio/library.db"
table = "papers"
path_field = "file_path"
title_field = "title"
paths = "relative"
info_fields = ["authors", "year", "venue"]

[profiles.papers.preprocess]
by_type = { md = [{ op = "strip_frontmatter" }] }
steps = [
  { op = "take_section",
    start = "(?im)^\\s*abstract\\b",
    stop  = "(?im)^\\s*1?\\.?\\s*introduction\\b",
    on_missing = "keep" },
  { op = "drop_to_end", start = "(?im)^\\s*(references|bibliography)\\b" },
]

# An image corpus: captured with CLIP, captioned with BLIP for keywords and labels.
[profiles.art_references.paths]
directories = ["~/art_references"]
patterns = ["*.png", "*.jpg", "*.jpeg", "*.webp", "*.tiff", "*.tif", "*.bmp"]

[profiles.art_references.embedding]
modality = "image"
model = "clip-ViT-B-32"
# Defaults to the multilingual CLIP text tower when omitted.
text_model = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

[profiles.art_references.captioning]
model = "Salesforce/blip-image-captioning-base"
```
