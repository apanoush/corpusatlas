# Topic modeling

What happens between "we have a matrix of embeddings" and "we have a labeled topic map".
All of it lives in `src/corpus_atlas/topic_modeler.py`.

```
embeddings (N x 384, L2-normalized)      docs (N strings)
        |                                    |
        +--> HDBSCAN.fit_predict()           |
        |        -> topics: int per document |
        |                                    |
        +--> per-cluster TfidfVectorizer <---+
        |        -> keywords: top 10 terms   |
        |
        +--> local LLM (optional)
                 -> labels: 3-7 word phrase
```

Entry point:

```python
run_topic_modeling(embeddings, docs, min_topic_size, min_samples,
                   cluster_selection_method, stopwords, llm_model_name,
                   llm_device, llm_cache_dir)
   -> (topics: np.ndarray, labels: dict[int, str], keywords: dict[int, list[str]])
```

Clustering never sees the text; it only sees vectors. The text is used afterwards to
name what was clustered.

## 1. Clustering

```python
HDBSCAN(
    min_cluster_size=min_topic_size,      # config: topic_modeling.min_topic_size
    min_samples=min_samples,              # config: topic_modeling.min_samples
    metric="euclidean",
    cluster_selection_method=cluster_selection_method,   # config: "eom"
    prediction_data=True,
).fit_predict(embeddings)
```

HDBSCAN is used directly rather than through BERTopic: the embeddings are already
computed and cached, so the only thing needed is a density-based clusterer.

Notes on the choices:

- **`metric="euclidean"`** on L2-normalized vectors. Normalization makes euclidean
  distance rank documents in the same relative order as cosine distance, so the two are
  close, but they are not identical. This is the setting inherited from the current code;
  if clustering looks wrong, this is one of the two knobs to try (the other being
  dimensionality reduction, which is not currently applied).
- **No dimensionality reduction before clustering.** HDBSCAN runs on the full 384
  dimensions. UMAP is used only for the visualization, where its output is never fed back
  into clustering.
- **`prediction_data=True`** is set but the resulting soft-membership structures are not
  used anywhere. Outliers are identified by the `-1` label alone.
- **Determinism.** HDBSCAN has no random state; given the same vectors in the same order
  with the same parameters it produces the same labels.

The output is one integer per document. `-1` means "noise": this document did not belong
to any dense region. Every other value is a topic id, and ids are contiguous from `0`.

## 2. Keywords

Keywords come from a `TfidfVectorizer` fitted on **one synthetic document per topic**,
built by concatenating every document in that topic:

```python
TfidfVectorizer(stop_words=list(stopwords), ngram_range=(1, 2))
```

For each topic row of the resulting matrix, the 10 highest-scoring terms are kept
(`row.argsort()[::-1][:10]`, discarding zero scores). Unigrams and bigrams are both
candidates, so phrases like `bayesian model` compete with single words.

This is the same idea as BERTopic's c-TF-IDF (a TF-IDF over the concatenation of each
cluster) implemented with scikit-learn directly. Differences from BERTopic worth knowing:

- BERTopic's class-based TF-IDF weights terms by how *distinctive* a cluster's term is
  across clusters; `TfidfVectorizer` here is fit only on the cluster documents, so the
  score reflects term frequency within the cluster shaped by IDF over clusters rather
  than over documents. Terms common to every topic still get down-weighted, but the
  weighting is not identical.
- The vocabulary is per-cluster-fit on the concatenated corpus, meaning one shared
  vocabulary across all topic rows, which is what makes the rows comparable.
- Scores are only comparable *within* a topic. The `words` command prints them as ranks,
  not as absolute scores.

## 3. Stopwords

`_build_stopwords(extra)` unions four sources:

| Source | Origin |
|---|---|
| `ENGLISH_STOP_WORDS` | scikit-learn |
| `FRENCH_STOPWORDS` | `topic_modeler.py`, 187 hand-listed French function words |
| `LATEX_STOPWORDS` | `topic_modeler.py`, 151 LaTeX commands and math symbols |
| `topic_modeling.extra_stopwords` | config, lower-cased before merging |

The French list exists because the local development corpus is French notes; the LaTeX
list exists because raw LaTeX commands otherwise dominate keyword lists extracted from
technical Markdown. The union is 644 terms: 318 from scikit-learn, 187 French, and 151
LaTeX. Eleven scikit-learn terms overlap with the custom lists, and the custom lists share
one term (`le`).

The set is passed to scikit-learn as `stop_words`, so removal happens inside its
analyzer: stopwords never become features. The default tokenizer also drops single
characters (`(?u)\b\w\w+\b`), so one-letter entries such as `m`, `n`, `x` are redundant
but harmless.

To extend, add to `extra_stopwords` in `config.toml`; no code change is needed.

**Known warning.** scikit-learn prints
`UserWarning: Your stop_words may be inconsistent with your preprocessing. Tokenizing
the stop words generated tokens ['ci'] not in stop_words` on every run.

Cause: `ceux-ci` is in `FRENCH_STOPWORDS`. Its analyzer splits it into `ceux` and `ci`,
removes `ceux` (it is itself a stopword), and leaves `ci`, which is not in the set. The
warning is harmless: the vocabulary and the scores are unaffected. Adding `"ci"` to
`FRENCH_STOPWORDS` or to `extra_stopwords` would silence it.

## 4. Labeling

If `llm_model_name` is non-empty (and `--skip-llm` was not passed), a HuggingFace
`text-generation` pipeline runs once per topic to turn the keyword list into a short
label.

The prompt is passed as a **message list**, not a string, so the pipeline applies the
model's chat template:

| Role | Content |
|---|---|
| `system` | `You name research topics. Reply with only a short academic label of 3 to 7 words, with no explanation, no quotes, and no trailing punctuation.` |
| `user` | `Keywords: <kw1>, <kw2>, ...` |

Decoding is greedy and capped at `LABEL_MAX_NEW_TOKENS` (24), passed as a
`GenerationConfig` built inside `_label_with_llm`:

```python
GenerationConfig(max_new_tokens=24, do_sample=False)
```

Passing those as keyword arguments instead would work but makes transformers emit a
deprecation warning on every topic, which floods the terminal. The `transformers` import
itself lives inside `_label_with_llm` as well, so commands that do not name topics never
pay for loading it.

The reply is read from the last message of the returned conversation and reduced to a
label by `_clean_label()`:

1. strip surrounding whitespace;
2. keep only the first line;
3. strip leading and trailing quote characters;
4. reject the result if it is empty or longer than `MAX_LABEL_CHARS` (80).

**Why the chat template matters.** The default model is instruction-tuned and expects a
templated conversation. Feeding it a bare prompt string makes it continue the prompt in
its own voice. Measured on the same keywords, before and after:

| Approach | Result |
|---|---|
| bare prompt string, split on `Label:` | `"[vertex, edge, vertex, edge, path, path spanning, edges, connectivity]"` |
| bare prompt string, split on `Label:` | `"lattice boolean algebra\n\nAnswer: [response_options]\n\nThe answer is: lattice boolean algebra"` |
| message list, first line, cleaned | `"Group theory, ideals in rings, subgroups, varieties, field extensions"` |

The `Label:`-splitting the code used to do was fragile in the other direction too: with
`google/flan-t5-base` it returned an empty string, because `pipeline("text-generation")`
does not support `T5ForConditionalGeneration` (transformers warns and generates nothing),
and this build registers no `text2text-generation` task. Encoder-decoder models are
therefore not usable as drop-in labelers here.

Fallbacks, applied per topic:

| Condition | Label |
|---|---|
| `topic_id == -1` | `"Outliers"` (always) |
| `llm_model_name` empty (`--skip-llm`) | top four keywords joined by spaces |
| topic has no keywords | `"Topic <id>"` |
| cleaned reply is empty, over-long, or rejected | top four keywords joined by spaces |
| the pipeline call raised | top four keywords joined by spaces, plus a logged warning |

Generation failures are logged at `warning` level by the `corpus_atlas.topic_modeler`
logger rather than swallowed, and never abort the run.

### Default model

`Qwen/Qwen2.5-0.5B-Instruct`, a 0.5B-parameter instruction model that runs on CPU in
about 2.7 s per topic, roughly 1.5 minutes for a 31-topic run.
Labels it cannot produce cleanly degrade to keyword joins, so a bad label is never an
error. Since the model is not a topic expert, skim the output rather than trusting it
blindly: topics whose keywords are LaTeX commands, URLs, or scraped boilerplate tend to
get the keywords echoed back as the label, which is still useful as a compact summary.
To correct labels by hand, run `topics --output-json`, edit the JSON, and pass it back
through `visualize --json-input`.

## 5. Outliers

Topic `-1` holds documents HDBSCAN could not place. They are:

- **excluded** from the `topics` and `words` tables and from `--topic-id` lookups;
- **included** in the visualization as their own legend entry and point color, labeled
  `Outliers`;
- **included** in the `--output-json` output (with `topic_id: -1`).

Counting topics always subtracts the outlier bucket:

```python
num_topics = len(set(topics)) - (1 if -1 in topics else 0)
```

If the outlier share is large, lower `min_samples` or `min_topic_size`; see below.

## Robustness

`run_topic_modeling()` degrades instead of raising. Three inputs that used to crash are
now handled:

| Input | Old behaviour | New behaviour |
|---|---|---|
| `len(embeddings) <= min_samples` (e.g. one document with `min_samples = 1`) | `ValueError: k must be less than or equal to the number of training points`, from HDBSCAN's KD-tree query for `k = min_samples + 1` | returns an all-outlier result: every document gets `-1`, `labels == {-1: "Outliers"}`, empty keywords |
| clustering finds no cluster (all `-1`) | `ValueError: empty vocabulary`, from `TfidfVectorizer.fit_transform([])` | skips keyword extraction, returns only the outlier label |
| clusters exist but every one reduces to stopwords or numbers | same `empty vocabulary` error | keywords are empty per topic, labels fall back to `"Topic <id>"` |

The first case is an HDBSCAN requirement, not a bug in this code: its KD-tree query uses
`k = min_samples + 1`, so a corpus with fewer points than that cannot be clustered at
all. The other two come from scikit-learn, which raises whenever the vocabulary ends up
empty.

These are covered by `tests/test_topic_modeler.py`. On a healthy 1,154-document local
snapshot the guards were inert and the result was 31 topics and 579 outliers.

## Tuning

| Symptom | Knob | Direction |
|---|---|---|
| Too many small, noisy topics | `min_topic_size` | raise (5 -> 10 -> 20) |
| Everything collapses into one topic or all outliers | `min_topic_size` | lower |
| Too many documents left as outliers | `min_samples` | lower (1 is already the floor) |
| Clusters too permissive, outliers absorbed | `min_samples` | raise |
| Want finer, more numerous topics | `cluster_selection_method` | `eom` -> `leaf` |
| Want broader, more stable topics | `cluster_selection_method` | `leaf` -> `eom` |
| Keywords dominated by domain boilerplate | `extra_stopwords` | add terms |
| Keywords too generic / single words only | `ngram_range` | fixed at `(1, 2)` in code |

`eom` (excess of mass) is HDBSCAN's default and tends to select the larger, more
prominent cluster at each level; `leaf` descends to the smallest stable clusters and
usually yields more topics with tighter membership.

`min_topic_size` and `min_samples` are read from `config.toml` on every run, so tuning is
a loop of "edit the file, run `corpus-atlas topics`" with no cache invalidation cost:
clustering does not write to the database.

### Reference run

This is a historical measurement, not a claim about your corpus. With
`min_topic_size = 5`, `min_samples = 1`, `eom`, and no LLM, over a 1,154-document local
snapshot:

| Metric | Value |
|---|---|
| Topics found | 31 |
| Outliers | 579 of 1,154 (50.2%) |
| Topic size, min / median / max | 5 / 8 / 218 |

Half that corpus landed in the outlier bucket, the most visible effect of
`min_samples = 1` combined with `min_topic_size = 5` on 384-dimensional data: HDBSCAN
demands a dense region before claiming a document, and most of that corpus is
heterogeneous notes. If that share is too high for your use, `min_topic_size` is the
first knob to lower; if topics are too fragmented, raise it. See the table above.

Run `corpus-atlas topics` to see the actual count and sizes for your own parameters.

## Debugging a run

```bash
uv run corpus-atlas topics                 # labels + sizes + top keywords
uv run corpus-atlas words -n 20            # deeper keyword list per topic
uv run corpus-atlas words -t 3             # one topic, ranked table
uv run corpus-atlas topics --skip-llm      # keywords only, no model download
uv run corpus-atlas topics -o t.json       # inspect/patch labels offline
```
