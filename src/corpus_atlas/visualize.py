from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np

from corpus_atlas.config import expand_path
from corpus_atlas.thumbnails import DEFAULT_MAX_EDGE, thumbnails_for_paths
from corpus_atlas.viz_template import TEMPLATE

#: Shown in the browser tab, the side panel header and the Plotly pane.
MAP_TITLE = "Topic Map"

#: Hover text shows at most this many source metadata fields, each this many characters.
MAX_HOVER_FIELDS = 6
MAX_HOVER_VALUE_CHARS = 80


def _metadata_hover(metadata: dict | None) -> str:
    """Render per-document metadata as extra hover lines, or "" when there is none."""
    if not metadata:
        return ""
    lines = []
    for key, value in list(metadata.items())[:MAX_HOVER_FIELDS]:
        if value is None:
            continue
        text = str(value)
        if len(text) > MAX_HOVER_VALUE_CHARS:
            text = text[: MAX_HOVER_VALUE_CHARS - 3] + "..."
        lines.append(f"<br>{escape(str(key))}: {escape(text)}")
    return "".join(lines)


def build_visualization(
    embeddings: np.ndarray,
    topics: np.ndarray,
    topic_labels: dict[int, str],
    file_paths: list[str],
    titles: list[str],
    umap_metric: str = "cosine",
    umap_random_state: int = 42,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    min_label_size: int = 15,
    metadata: list[dict] | None = None,
    file_types: list[str] | None = None,
    thumbnails: bool = True,
    thumbnail_size: int = DEFAULT_MAX_EDGE,
    output_path: str = "topic_map.html",
) -> str:
    """Project the embeddings to 2D and write a self-contained interactive HTML map.

    The page fills the browser window and carries its own side panel for topic
    visibility. Returns the absolute path of the written file.

    When ``thumbnails`` is set and image documents are present, each image point carries
    an embedded preview that the hover card shows. ``file_types`` is aligned with
    ``file_paths``; without it the suffix is read from each path.
    """
    # Imported here rather than at module level: umap pulls in numba, which takes
    # several seconds to import, and most commands never call this function.
    from umap import UMAP

    reducer = UMAP(
        n_components=2,
        metric=umap_metric,
        random_state=umap_random_state,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        low_memory=True,
    )
    coords = reducer.fit_transform(embeddings)

    thumbs: list[str | None] = [None] * len(file_paths)
    if thumbnails:
        thumbs = thumbnails_for_paths(file_paths, file_types, max_edge=thumbnail_size)
    # Native hover labels cannot render images, so when any thumbnail exists the whole
    # tooltip is drawn by a custom HTML card (see viz_template) instead of Plotly's.
    use_custom_hover = any(thumb is not None for thumb in thumbs)

    figure, topics_meta = _build_figure(
        coords,
        topics,
        topic_labels,
        file_paths,
        titles,
        min_label_size,
        metadata,
        thumbs=thumbs,
        use_custom_hover=use_custom_hover,
    )

    out = expand_path(output_path).resolve()
    out.write_text(
        render_html(figure, MAP_TITLE, topics_meta, use_custom_hover=use_custom_hover),
        encoding="utf-8",
    )
    return str(out)


def _build_figure(
    coords: np.ndarray,
    topics: np.ndarray,
    topic_labels: dict[int, str],
    file_paths: list[str],
    titles: list[str],
    min_label_size: int = 15,
    metadata: list[dict] | None = None,
    thumbs: list[str | None] | None = None,
    use_custom_hover: bool = False,
) -> tuple[object, list[dict]]:
    """Build the Plotly figure and the metadata the side panel needs.

    One scatter trace per topic. Centroid annotations are drawn only for topics with at
    least ``min_label_size`` documents, so a corpus of dozens of topics stays legible.
    ``metadata``, aligned with ``file_paths``, adds per-document lines to the hover text.

    When ``use_custom_hover`` is true the native hover label is suppressed
    (``hoverinfo="none"``) and each point's thumbnail (from ``thumbs``, aligned with
    ``file_paths``) is attached as ``customdata``; the page template then draws the hover
    card itself. Returns ``(figure, topics_meta)`` where each metadata entry records the
    trace index, label, colour, size and the index of its annotation (or ``None``).
    """
    import plotly.graph_objects as go

    unique_topics = sorted({int(t) for t in topics})
    colors = _generate_colors(len(unique_topics))

    figure = go.Figure()
    topics_meta: list[dict] = []
    annotations: list[dict] = []

    for idx, topic_id in enumerate(unique_topics):
        mask = topics == topic_id
        if not mask.any():
            continue

        label = topic_labels.get(topic_id, f"Topic {topic_id}")
        color = colors[idx % len(colors)]
        size = int(mask.sum())
        positions = np.where(mask)[0]

        hover_texts = []
        trace_thumbs = []
        for i in positions:
            document_metadata = (
                metadata[i] if metadata is not None and i < len(metadata) else None
            )
            title_text = titles[i] or Path(file_paths[i]).stem
            # Escaped because the hover card writes this string with innerHTML.
            hover_texts.append(
                f"<b>{escape(title_text)}</b><br>"
                f"Topic: {escape(label)}<br>Path: {escape(file_paths[i])}"
                f"{_metadata_hover(document_metadata)}"
            )
            thumb = thumbs[i] if thumbs is not None and i < len(thumbs) else None
            trace_thumbs.append(thumb or "")

        figure.add_trace(
            go.Scatter(
                x=coords[mask, 0],
                y=coords[mask, 1],
                mode="markers",
                name=label,
                marker={
                    "size": 7,
                    "color": color,
                    "opacity": 0.75,
                    "line": {"width": 0.5, "color": "rgba(0,0,0,0.3)"},
                },
                text=hover_texts,
                hoverinfo="none" if use_custom_hover else "text",
                customdata=trace_thumbs if use_custom_hover else None,
            )
        )

        annotation_index: int | None = None
        if size >= min_label_size:
            annotation_index = len(annotations)
            annotations.append(
                {
                    "x": float(np.mean(coords[mask, 0])),
                    "y": float(np.mean(coords[mask, 1])),
                    "text": f"<b>{label}</b>",
                    "showarrow": True,
                    "arrowhead": 2,
                    "arrowsize": 1,
                    "arrowwidth": 1.5,
                    "arrowcolor": "#555",
                    "ax": 0,
                    "ay": -25,
                    "font": {"size": 11, "color": "#222"},
                    "bgcolor": "rgba(255,255,255,0.8)",
                    "borderpad": 4,
                }
            )

        topics_meta.append(
            {
                "index": len(figure.data) - 1,
                "label": label,
                "color": color,
                "size": size,
                "annotation_index": annotation_index,
            }
        )

    figure.update_layout(
        autosize=True,
        margin={"l": 8, "r": 8, "t": 40, "b": 8},
        title={"text": MAP_TITLE, "x": 0.01, "xanchor": "left", "font": {"size": 16}},
        showlegend=False,
        annotations=annotations,
        template="plotly_white",
        hovermode="closest",
    )
    figure.update_xaxes(showticklabels=False, title="")
    figure.update_yaxes(showticklabels=False, title="")

    return figure, topics_meta


def render_html(
    figure: object,
    title: str,
    topics_meta: list[dict],
    use_custom_hover: bool = False,
) -> str:
    """Wrap a Plotly figure in the page template.

    Kept separate from :func:`build_visualization` so it can be tested without running
    UMAP. The graph fragment is generated with ``full_html=False`` and plotly.js embedded,
    so the resulting file opens offline. When ``use_custom_hover`` is true the template
    draws the hover card itself, because the card can show an image where Plotly's native
    label cannot.
    """
    import plotly.io as pio

    graph = pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=True,
        div_id="graph",
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )
    topics_json = json.dumps(topics_meta).replace("</", "<\\/")

    return (
        TEMPLATE.replace("__TITLE__", escape(title))
        .replace("__TOPICS_JSON__", topics_json)
        .replace("__USE_CUSTOM_HOVER__", "true" if use_custom_hover else "false")
        .replace("__GRAPH__", graph)
    )


def _generate_colors(n: int) -> list[str]:
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
        "#aec7e8",
        "#ffbb78",
        "#98df8a",
        "#ff9896",
        "#c5b0d5",
        "#c49c94",
        "#f7b6d2",
        "#c7c7c7",
        "#dbdb8d",
        "#9edae5",
    ]
    return [palette[i % len(palette)] for i in range(n)]
