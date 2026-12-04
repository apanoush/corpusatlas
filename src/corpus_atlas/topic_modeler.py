from __future__ import annotations

import logging

import numpy as np
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

logger = logging.getLogger(__name__)


def _words(block: str) -> frozenset[str]:
    """Read a whitespace-separated block of words into a frozenset.

    Keeps the stopword tables below greppable and compact instead of one word per line.
    """
    return frozenset(block.split())


FRENCH_STOPWORDS: frozenset[str] = _words(
    """
a ai aient ainsi aller allons alors après
as au aucun aucune aura aurai auraient aurait
auras aussi autre autres avant avec avez avoir
avons beaucoup bien bon ce cela celui cependant
ces cette ceux ceux-ci chacun chaque chez comme
comment dans de depuis des deux devrait dire
dit doit donc dos droite du elle elles
en encore entre es est et eu eux
fait faites faut fois font français haut homme
hommes ici il ils je jour jusqu juste
l la le les leur leurs lorsque lui
m ma maintenant mais me mes moi moins
mon monde même n ne nommés nos notre
nous nouveaux on ont ou où par parce
pas pendant personne peut peuvent peux plupart plus
plusieurs pour pourquoi pouvait pouvez qu quand que
quel quelle quelles quels qui quoi s sa
sans se sera serait ses si soit sommes
son sont sous suis sur t ta tandis
tel telle tes toi ton toujours tous tout
trop très un une unes uns va vais
vers veut veux vie voici voilà vont vos
votre vous y à étaient était étant état
été êtes être
    """
)

LATEX_STOPWORDS: frozenset[str] = _words(
    """
align aligned approx ar arccos arcsin arctan arg
ast asymp bmatrix bold bot bowtie bullet cap
cdot cdots chi choose circ coloneqq cong cos
cosh cot coth csc dagger ddagger det dfrac
dim displaystyle documentclass end equiv exists exp forall
frac gcd geq gets gg hom hookleftarrow hookrightarrow
idotsint iiint iint in infty int intercal item
label langle lceil le left leftarrow leftrightarrow leq
lfloor lg lim limits ll longleftarrow longleftrightarrow longmapsto
longrightarrow lor mapsto max mid min mp mu
nabla neq notag notin nu oint omega operatorname
otimes overset parallel partial pm pmatrix pmod precapprox
precnapprox propto qquad quad rangle rceil re ref
rfloor right rightarrow sec setminus sim simeq sin
sinh sqrt stackrel star sub subseteq succapprox succnapprox
sum sup supseteq tan tanh tau text textbf
textit textstyle tfrac therefore tilde times to top
triangle triangleleft triangleright usepackage varepsilon vdots vec vmatrix
wedge widehat widetilde wp wr xi zeta
    """
)


#: System prompt used for LLM topic naming. The prompt deliberately asks for the label
#: alone, so that a single-line completion is enough to recover a usable label.
LABEL_SYSTEM_PROMPT = (
    "You name research topics. Reply with only a short academic label of 3 to 7 "
    "words, with no explanation, no quotes, and no trailing punctuation."
)

#: Completions longer than this are rejected and fall back to keyword labels.
MAX_LABEL_CHARS = 80

#: Greedy decoding, short enough that a model cannot wander off into prose.
LABEL_MAX_NEW_TOKENS = 24


def _build_stopwords(extra: list[str] | None = None) -> frozenset[str]:
    stop = set(ENGLISH_STOP_WORDS)
    stop.update(FRENCH_STOPWORDS)
    stop.update(LATEX_STOPWORDS)
    if extra:
        stop.update(w.lower() for w in extra)
    return frozenset(stop)


def _pipeline_device(device: str) -> int | str:
    """Map a configured device to what a transformers pipeline expects.

    ``"cpu"`` becomes ``-1`` (transformers' sentinel for the CPU); anything else is
    passed through so ``"cuda"``, ``"cuda:1"``, and ``"mps"`` select the right device.
    The previous ``else 0`` silently pinned every non-CPU device to CUDA 0.
    """
    return -1 if device == "cpu" else device


def _keyword_label(keywords: list[str]) -> str:
    """Join the leading keywords into a label, used as the LLM-free fallback."""
    return " ".join(keywords[:4])


def _fallback_label(topic_id: int, keywords: list[str]) -> str:
    """Label a topic from its keywords, or by id when it has none."""
    return _keyword_label(keywords) or f"Topic {topic_id}"


def _clean_label(text: str) -> str:
    """Reduce a raw model completion to a single short label.

    Returns an empty string when nothing usable survives, so callers can fall back to
    keyword labels instead of storing boilerplate or an echoed keyword list.
    """
    stripped = text.strip()
    if not stripped:
        return ""
    first_line = stripped.splitlines()[0].strip().strip("\"'").strip()
    if not first_line or len(first_line) > MAX_LABEL_CHARS:
        return ""
    return first_line


def _cluster_keywords(
    topics: np.ndarray,
    docs: list[str],
    unique_topics: list[int],
    stopwords: frozenset[str] | None,
) -> dict[int, list[str]]:
    """Top TF-IDF terms per topic, fitting one synthetic document per topic.

    Degraded to empty keyword lists when the vocabulary turns out to be empty, which
    happens when every document in every cluster reduces to stopwords or numbers.
    """
    vectorizer = TfidfVectorizer(
        stop_words=list(stopwords) if stopwords else "english",
        ngram_range=(1, 2),
    )

    cluster_texts = [
        " ".join(doc for doc, m in zip(docs, topics == tid) if m)
        for tid in unique_topics
    ]

    try:
        tfidf_matrix = vectorizer.fit_transform(cluster_texts)
    except ValueError:
        return {tid: [] for tid in unique_topics}

    feature_names = vectorizer.get_feature_names_out()

    keywords: dict[int, list[str]] = {}
    for i, tid in enumerate(unique_topics):
        row = tfidf_matrix[i].toarray().flatten()
        top_indices = row.argsort()[::-1][:10]
        keywords[tid] = [feature_names[j] for j in top_indices if row[j] > 0]
    return keywords


def _label_with_llm(
    unique_topics: list[int],
    keywords: dict[int, list[str]],
    llm_model_name: str,
    llm_device: str,
    llm_cache_dir: str | None,
) -> dict[int, str]:
    """Name each topic with a local instruction-tuned model.

    The prompt is passed as a message list so the pipeline applies the model's chat
    template: the default model is an instruct model and returns instruct boilerplate
    when fed a bare prompt string. Any topic the model cannot name cleanly keeps its
    keyword label.
    """
    # Imported here: transformers pulls in torch, which costs seconds to import and is
    # not needed by the clustering path or by --skip-llm runs.
    from transformers import GenerationConfig, pipeline

    # Passed as a GenerationConfig rather than as keyword arguments so transformers
    # does not emit a deprecation warning per topic.
    generation_config = GenerationConfig(
        max_new_tokens=LABEL_MAX_NEW_TOKENS, do_sample=False
    )

    gen_pipeline = pipeline(
        "text-generation",
        model=llm_model_name,
        device=_pipeline_device(llm_device),
        cache_dir=llm_cache_dir or None,
    )

    labels: dict[int, str] = {}
    for tid in unique_topics:
        kws = keywords.get(tid, [])
        label = _fallback_label(tid, kws)
        if kws:
            try:
                output = gen_pipeline(
                    [
                        {"role": "system", "content": LABEL_SYSTEM_PROMPT},
                        {"role": "user", "content": f"Keywords: {', '.join(kws)}"},
                    ],
                    generation_config=generation_config,
                )
                label = (
                    _clean_label(output[0]["generated_text"][-1]["content"]) or label
                )
            except Exception as exc:  # noqa: BLE001 - any failure must not abort the run
                logger.warning("LLM labeling failed for topic %s: %s", tid, exc)
        labels[tid] = label
    return labels


def run_topic_modeling(
    embeddings: np.ndarray,
    docs: list[str],
    min_topic_size: int = 5,
    min_samples: int = 1,
    cluster_selection_method: str = "eom",
    stopwords: frozenset[str] | None = None,
    llm_model_name: str = "",
    llm_device: str = "cpu",
    llm_cache_dir: str | None = None,
) -> tuple[np.ndarray, dict[int, str], dict[int, list[str]]]:
    """Cluster embeddings, derive keywords per topic, and label each topic.

    Returns `(topics, labels, keywords)` keyed by plain ``int`` topic ids, with ``-1``
    reserved for outliers. Degrades to an all-outlier result rather than raising when
    the corpus is too small to cluster.
    """
    n_docs = len(embeddings)
    # HDBSCAN queries its KD-tree with k = min_samples + 1, so it needs more points
    # than that to run at all.
    if n_docs <= min_samples:
        return np.full(n_docs, -1, dtype=int), {-1: "Outliers"}, {}

    clusterer = HDBSCAN(
        min_cluster_size=min_topic_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method=cluster_selection_method,
        prediction_data=True,
    )
    topics = clusterer.fit_predict(embeddings)

    unique_topics = sorted({int(t) for t in topics} - {-1})
    keywords = (
        _cluster_keywords(topics, docs, unique_topics, stopwords)
        if unique_topics
        else {}
    )

    if llm_model_name:
        labels = _label_with_llm(
            unique_topics, keywords, llm_model_name, llm_device, llm_cache_dir
        )
    else:
        labels = {tid: _fallback_label(tid, kws) for tid, kws in keywords.items()}

    labels[-1] = "Outliers"

    return topics, labels, keywords
