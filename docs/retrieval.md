# Retrieval: search and similarity

Topic modeling is one use of the embedding cache; search and similarity are another.
Both read the same `items` and `embeddings` the pipeline already produces, so they add no
new artifact and no new dependency, and they never write to the database.

| Command | Input | Returns |
|---|---|---|
| `search QUERY` | free text | documents ranked by cosine similarity to the query |
| `similar PATH` | an embedded document | the documents nearest to it, excluding itself |

## How it works

```
query text ──embed──> (D,) vector ──cosine──> scores (N,) ──top-k──> ranked documents
                                          │
corpus: embeddings (N, D), already L2-normalized ─┘
```

1. For text profiles the query is embedded with `config.embedding.model`, the same model
   used for the corpus. A different model would put the query in a different space, so
   the command refuses to run when no embeddings exist for the requested model. Image
   profiles use `config.embedding.text_model` instead (see below).
2. `Embedder` L2-normalizes, so cosine similarity is a plain dot product against the
   `(N, D)` matrix of stored vectors.
3. `top_k` returns the highest scores using a partial sort when `k` is small relative to
   the corpus, so ranking cost grows with the corpus but stays cheap for a single query.

The logic lives in `src/corpus_atlas/retrieval.py` as pure functions over arrays:
`cosine_scores`, `top_k`, and `rank` (which returns `Hit` records). It is deliberately
independent of the database, the model, and the CLI, so it is unit-testable with plain
arrays.

### Image profiles (cross-modal search)

When the active profile has `embedding.modality = "image"`, the stored vectors are CLIP
image embeddings, so `search` embeds the query with `config.embedding.text_model` (the
multilingual CLIP text tower) instead of the corpus model. The two encoders map into the
same 512-dimensional space, so the cosine ranking is unchanged and a text query simply
retrieves the images nearest to it. `similar` needs no special case: it compares two
stored image vectors, which is ordinary image-to-image similarity.

## Cost and scale

Loading all embeddings and scoring them is O(N * D) per query and needs no index:

| Corpus size | Matrix in memory (384-d float32) | Fit |
|---|---|---|
| ~1,200 (local dev corpus) | 1.8 MB | instant |
| 100,000 | 154 MB | still fine with numpy |
| 1,000,000+ | 1.5 GB | needs an approximate index (HNSW, faiss, or sqlite-vec) |

The current implementation is brute force. That is a deliberate choice: at this corpus
size an index would add a dependency to save microseconds. The threshold to revisit is
roughly 100k documents; past it, replace the matrix scan in `retrieval.py` with an ANN
index and keep the `Hit` interface unchanged.

Two costs are outside the ranking itself: decoding every embedding blob from SQLite on
each invocation, and loading the sentence-transformer to embed the query. Neither is
cached across process runs today.

## Quality caveat: document-level vectors

Each document has one vector, and `all-MiniLM-L6-v2` truncates its input at 256 word
pieces with no warning. For a long PDF, the vector therefore
represents roughly the opening section, and search ranks on that. Clustering tolerates
this; passage-level search does not. The fix is chunking long documents before embedding,
which would also change what topic modeling sees and is out of scope for now.

A related consequence is that near-duplicate files score close to 1.0 and appear next to
each other in results. A note that was copied under two roots produces a twin at score
1.0 before its actual neighbours.

## Output

Both commands print a Rich table by default, or JSON on stdout with `--json`:

```json
[
  {
    "item_id": 1677,
    "path": "/corpus/graph theory.md",
    "title": "graph theory",
    "score": 1.0
  }
]
```

`score` is rounded to four decimals in the JSON output and cosine similarity in `[-1, 1]`.
Scores are comparable across the results of a single query.

## Examples

```bash
corpus-atlas search "gradient descent convergence" -k 10
corpus-atlas search "graph theory vertices edges" -k 5 --json > hits.json
corpus-atlas similar "path/to/note.md" -k 5
corpus-atlas similar "path/to/note.md" -k 5 --json
```

`similar` resolves the argument to an absolute path before looking it up, matching how
`extract` stores `file_path`. A path with no embedding exits with status 1 and a message
telling you to run `extract` and `embed` first.

## Relationship to the rest of the tool

| Concern | Consumer of the cache |
|---|---|
| topic discovery | `topic_modeler` + `visualize` |
| query and neighbours | `retrieval` |

Both see the same vectors, so a change to the embedding model invalidates both at the
same time and is recomputed once by `embed`. This is the reason the cache is the shared
substrate rather than a per-feature index: one embedding pass serves every consumer.
