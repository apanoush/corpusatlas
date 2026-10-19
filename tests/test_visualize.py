"""Unit tests for the topic map figure and the HTML shell.

They exercise `_build_figure` and `render_html` directly, so no UMAP projection and no
model are involved.
"""

import json
import re

import numpy as np

from corpus_atlas.visualize import (
    MAP_TITLE,
    _build_figure,
    _generate_colors,
    render_html,
)


def _fixture(
    min_label_size: int = 15,
) -> tuple[np.ndarray, np.ndarray, dict[int, str], list[str], list[str], list[dict]]:
    rng = np.random.default_rng(0)
    sizes = {0: 20, 1: 8, 2: 3, -1: 4}
    blocks = []
    topics: list[int] = []
    for topic_id, count in sizes.items():
        center = np.array([topic_id * 3.0, topic_id * 2.0])
        blocks.append(center + rng.standard_normal((count, 2)))
        topics.extend([topic_id] * count)

    coords = np.vstack(blocks)
    topic_array = np.array(topics)
    labels = {0: "alpha", 1: "beta", 2: "gamma", -1: "Outliers"}
    paths = [f"/docs/{i}.md" for i in range(len(topic_array))]
    titles = [f"doc {i}" for i in range(len(topic_array))]

    figure, meta = _build_figure(
        coords, topic_array, labels, paths, titles, min_label_size
    )
    return figure, topic_array, labels, paths, titles, meta


class TestBuildFigure:
    def test_one_trace_per_topic(self):
        figure, _topics, labels, _paths, _titles, meta = _fixture()

        assert len(figure.data) == 4
        assert len(meta) == 4
        assert {trace.name for trace in figure.data} == set(labels.values())

    def test_meta_records_trace_index_color_and_size(self):
        _figure, _topics, _labels, _paths, _titles, meta = _fixture()

        assert [entry["index"] for entry in meta] == [0, 1, 2, 3]
        sizes = {entry["label"]: entry["size"] for entry in meta}
        assert sizes == {"alpha": 20, "beta": 8, "gamma": 3, "Outliers": 4}
        assert all(entry["color"].startswith("#") for entry in meta)

    def test_annotations_only_for_topics_at_or_above_threshold(self):
        _figure, _topics, _labels, _paths, _titles, meta = _fixture(min_label_size=15)

        by_label = {entry["label"]: entry for entry in meta}
        assert by_label["alpha"]["annotation_index"] == 0
        assert by_label["beta"]["annotation_index"] is None
        assert by_label["gamma"]["annotation_index"] is None
        assert by_label["Outliers"]["annotation_index"] is None

    def test_threshold_is_inclusive(self):
        _figure, _topics, _labels, _paths, _titles, meta = _fixture(min_label_size=20)
        by_label = {entry["label"]: entry for entry in meta}
        assert by_label["alpha"]["annotation_index"] == 0

        _figure, _topics, _labels, _paths, _titles, meta = _fixture(min_label_size=21)
        assert all(entry["annotation_index"] is None for entry in meta)

    def test_layout_is_responsive_and_legend_is_hidden(self):
        figure, _topics, _labels, _paths, _titles, _meta = _fixture()

        assert figure.layout.showlegend is False
        assert figure.layout.autosize is True
        assert figure.layout.width is None
        assert figure.layout.height is None

    def test_native_hover_is_the_default(self):
        figure, _topics, _labels, _paths, _titles, _meta = _fixture()

        assert all(trace.hoverinfo == "text" for trace in figure.data)
        assert all(trace.customdata is None for trace in figure.data)

    def test_hover_text_escapes_title_and_path(self):
        coords = np.zeros((1, 2))
        topics = np.array([0])

        figure, _meta = _build_figure(
            coords, topics, {0: "lab"}, ["/a/<b>.md"], ["<script>"], 15, None
        )

        text = figure.data[0].text[0]
        assert "<script>" not in text
        assert "&lt;script&gt;" in text
        assert "&lt;b&gt;" in text

    def test_custom_hover_attaches_thumbnails_and_hides_native_label(self):
        rng = np.random.default_rng(1)
        coords = rng.standard_normal((4, 2))
        topics = np.array([0, 0, 0, 0])
        labels = {0: "alpha"}
        paths = ["/img/one.png", "/doc/two.md", "/img/three.png", "/doc/four.md"]
        titles = ["one", "two", "three", "four"]
        thumbs = [
            "data:image/webp;base64,AAA",
            None,
            "data:image/webp;base64,BBB",
            None,
        ]

        figure, _meta = _build_figure(
            coords,
            topics,
            labels,
            paths,
            titles,
            15,
            None,
            thumbs=thumbs,
            use_custom_hover=True,
        )

        trace = figure.data[0]
        assert trace.hoverinfo == "none"
        assert list(trace.customdata) == [
            "data:image/webp;base64,AAA",
            "",
            "data:image/webp;base64,BBB",
            "",
        ]
        assert len(trace.text) == 4


class TestRenderHtml:
    def test_shell_contains_panes_and_controls(self):
        figure, _topics, _labels, _paths, _titles, meta = _fixture()
        html = render_html(figure, MAP_TITLE, meta)

        for marker in ('id="plot-pane"', 'id="panel"', 'id="topic-list"', 'id="graph"'):
            assert marker in html
        for control in (
            'id="all"',
            'id="none"',
            'id="theme"',
            'id="aspect"',
            'id="filter"',
        ):
            assert control in html

    def test_full_viewport_sizing_css_present(self):
        figure, _topics, _labels, _paths, _titles, meta = _fixture()
        html = render_html(figure, MAP_TITLE, meta)

        assert "height: 100%" in html
        assert "height: 100% !important" in html
        assert "100vw" not in html  # full height comes from the 100% chain, not vw/vh

    def test_topic_metadata_is_injected_as_parseable_json(self):
        figure, _topics, _labels, _paths, _titles, meta = _fixture()
        html = render_html(figure, MAP_TITLE, meta)

        match = re.search(r"var TOPICS = (\[.*?\]);", html, re.DOTALL)
        assert match is not None
        injected = json.loads(match.group(1))
        assert len(injected) == 4
        assert {entry["label"]: entry["size"] for entry in injected} == {
            "alpha": 20,
            "beta": 8,
            "gamma": 3,
            "Outliers": 4,
        }

    def test_no_template_tokens_survive(self):
        figure, _topics, _labels, _paths, _titles, meta = _fixture()
        html = render_html(figure, "A <title>", meta)

        assert "__TITLE__" not in html
        assert "__TOPICS_JSON__" not in html
        assert "__USE_CUSTOM_HOVER__" not in html
        assert "__GRAPH__" not in html
        assert "A &lt;title&gt;" in html

    def test_custom_hover_flag_is_injected(self):
        figure, _topics, _labels, _paths, _titles, meta = _fixture()

        enabled = render_html(figure, MAP_TITLE, meta, use_custom_hover=True)
        assert "var USE_CUSTOM_HOVER = true;" in enabled
        assert 'id="hovercard"' in enabled

        disabled = render_html(figure, MAP_TITLE, meta)
        assert "var USE_CUSTOM_HOVER = false;" in disabled

    def test_plotly_config_is_embedded(self):
        figure, _topics, _labels, _paths, _titles, meta = _fixture()
        html = render_html(figure, MAP_TITLE, meta)

        assert "Plotly.newPlot" in html
        assert "responsive" in html
        assert "scrollZoom" in html


class TestGenerateColors:
    def test_cycles_when_more_topics_than_palette(self):
        colors = _generate_colors(25)
        assert len(colors) == 25
        assert colors[0] == colors[20]

    def test_returns_one_color_per_topic(self):
        assert len(_generate_colors(3)) == 3
