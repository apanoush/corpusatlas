# Profiles

A profile is a named set of overrides in `config.toml` for a distinct corpus: its own
folders, its own database, its own map, and its own preprocessing rules. It exists so one
tool can serve several unrelated collections (papers, notes, reports) without sharing
state.

## Declaring profiles

Top-level sections are the shared defaults; a profile deep-merges over them and wins.
Lists replace rather than concatenate. A profile lives inline under `[profiles.<name>]`
or in its own file (see [Profiles as files](#profiles-as-files)).

```toml
[embedding]
model = "all-MiniLM-L6-v2"      # shared by every profile

[paths]
db_path = "corpus_atlas.db"     # base; profiles derive their own if unset

[profiles.papers.paths]
directories = ["~/papers"]
patterns = ["*.pdf"]

[profiles.papers.preprocess]
steps = [ /* see preprocessing.md */ ]

[profiles.notes.paths]
directories = ["~/notes"]
patterns = ["*.md"]
db_path = "~/notes/notes.db"
```

```bash
uv run corpus-atlas profiles                 # list them
uv run corpus-atlas extract --help           # shared options, including -p
uv run corpus-atlas extract -p papers
uv run corpus-atlas run -p papers
uv run corpus-atlas info -p papers
uv run corpus-atlas search "widget deformation" -p papers
```

## Profiles as files

A profile can live in its own file instead, which keeps a large `config.toml` readable.
By default profiles are read from a `profiles/` directory next to the configuration file;
set `profiles_dir` in the config to point elsewhere (relative values resolve against the
configuration file's directory).

```toml
# config.toml -- shared defaults only
[paths]
db_path = "corpus_atlas.db"
```

```toml
# profiles/papers.toml -- the body that would sit under [profiles.papers] above
[paths]
directories = ["~/papers"]
patterns = ["*.pdf"]
```

The filename stem is the profile name, so `profiles/papers.toml` is selected with
`-p papers`. Inline tables and files are combined; a name declared in both places is an
error rather than a silent precedence. The shared defaults still come from the top-level
sections, so a file holds only what the profile changes, exactly as an inline table does.

A complete split example lives in [`examples/config/`](../examples/config/).

## Selecting a profile

- `-p/--profile NAME` on any command.
- `default_profile = "papers"` in the file, used when `-p` is absent.
- Neither: the top-level configuration is used and `config.profile` is `""`, which is the
  behaviour before profiles existed.

An unknown profile fails immediately and lists what is available:

```
unknown profile 'papers' (available: notes, reports)
```

## What a profile can override

Any section, with no special casing: `paths`, `embedding`, `captioning`,
`topic_modeling`, `llm`, `visualization`, `preprocess`, and `source` (see
[sources.md](sources.md)). Inheritance is per key, so a profile that sets only
`paths.directories` keeps the shared embedding model and clustering parameters.

## Image profiles

A profile whose `embedding.modality` is `"image"` treats its files as pictures rather
than text. Set the modality and the aligned text encoder:

```toml
[profiles.art_references.paths]
directories = ["~/art_references"]
patterns = ["*.png", "*.jpg", "*.jpeg", "*.webp", "*.tiff", "*.tif", "*.bmp"]

[profiles.art_references.embedding]
modality = "image"
model = "clip-ViT-B-32"                                          # image encoder
text_model = "sentence-transformers/clip-ViT-B-32-multilingual-v1"  # query encoder
```

What differs from a text profile:

- `extract` captions each image with BLIP (see the `[captioning]` section in
  [configuration.md](configuration.md)) and stores the caption as the document text. The
  file's bytes, not the caption, are hashed, so editing an image re-embeds it.
- `embed` stores CLIP image vectors rather than text vectors.
- `topics` and `words` cluster the image vectors and derive keywords and labels from the
  captions, so the output has the same shape as any text profile.
- `search` embeds the query with the text tower and ranks it against the image vectors
  (cross-modal search), while `similar` compares image vectors directly.

Everything else is unchanged: the same `-p/--profile` selection, the same derived
database and map names, and the same `run` -> `topics` -> `visualize` flow.

```bash
uv run corpus-atlas run -p art_references
uv run corpus-atlas search "un paysage de montagne au coucher du soleil" -p art_references
```

## Databases and maps never collide

If a profile does not set `paths.db_path` or `visualization.output`, they are derived from
the base value by inserting the profile name before the extension:

| Base | Profile `papers` |
|---|---|
| `corpus_atlas.db` | `corpus_atlas_papers.db` |
| `topic_map.html` | `topic_map_papers.html` |

This is deliberate: the most likely mistake with profiles is two of them silently sharing
one database, which would mix two corpora into one set of topics. Setting `db_path`
explicitly, as the `notes` profile does above, is supported and takes precedence.

Each profile therefore has an independent extraction and embedding cache. The same file
listed under two profiles is extracted and embedded twice, which is the accepted cost of
that isolation.

## Interaction with the cache

Because the content hash is computed over the *processed* text (see
[preprocessing.md](preprocessing.md)), each profile's cache is invalidated independently:
changing the `papers` preprocessing does not touch the `notes` database. Switching a
profile never re-embeds anything by itself.

## Inspecting one profile

```bash
uv run corpus-atlas profiles                       # name, directories, resolved database
uv run corpus-atlas info -p papers                 # active profile, DB, counts, config
uv run corpus-atlas inspect FILE -p papers         # text one file contributes after preprocessing
```
