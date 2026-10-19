# Visualization

`visualize.py` turns the embedding matrix plus topic assignments into a single
self-contained HTML file. Entry point:

```python
build_visualization(embeddings, topics, topic_labels, file_paths, titles,
                    umap_metric, umap_random_state, n_neighbors, min_dist,
                    min_label_size, output_path,
                    metadata=None, file_types=None, thumbnails=True,
                    thumbnail_size=160) -> str   # absolute output path
```

Internally it is split so the page can be tested without running UMAP:

| Function | Responsibility |
|---|---|
| `build_visualization` | UMAP projection, thumbnails, then writes the file |
| `_build_figure` | builds the Plotly figure and the side-panel metadata |
| `thumbnails.thumbnail_data_uri` | downscales one image and returns an embeddable data URI |
| `render_html` | wraps the figure in the page template (`viz_template.py`) |

## Projection

```python
UMAP(
    n_components=2,
    metric=umap_metric,              # config: umap_metric = "cosine"
    random_state=umap_random_state,  # config: umap_random_state = 42
    n_neighbors=n_neighbors,         # config: n_neighbors = 15
    min_dist=0.1,                    # hard-coded
    low_memory=True,
).fit_transform(embeddings)
```

Notes:

- This UMAP is **only for display**. Its output never feeds back into clustering, so
  moving points around on the map does not change topic membership, and re-running with
  a different `n_neighbors` costs nothing but the projection itself.
- `metric = "cosine"` is the right choice for L2-normalized sentence embeddings and is
  deliberately different from the `euclidean` metric HDBSCAN uses, which is a
  documented inconsistency rather than an accident.
- `random_state = 42` makes the layout reproducible. UMAP prints
  `UserWarning: n_jobs value 1 overridden to 1 by setting random_state. Use no seed for
  parallelism.` when this is set: seeding disables the parallel search. It is harmless
  and expected at this corpus size.
- `min_dist` is not exposed in `config.toml`. Lower it (e.g. `0.0`) for a tighter,
  more clumped map by editing the default argument in `visualize.py`.

## Page layout

The page fills the browser window: a two-pane flex row where the Plotly graph takes the
remaining space and a fixed 320 px side panel sits on the right.

```
+----------------------------------------+----------------------+
|  Plotly graph (fills the rest)         |  Topic Map           |
|                                        |  All  None  Dark ... |
|                                        |  [ filter topics ]   |
|                                        |  [x] topic label  218|
|                                        |  [x] topic label   84|
|                                        |  ...  (scrolls)      |
+----------------------------------------+----------------------+
```

This replaced Plotly's built-in legend. A corpus with dozens of topics produces dozens
of legend entries with long labels, and Plotly renders its legend into the SVG, so it
cannot scroll and simply overflows once the layout is full-viewport. The side panel is
renderable HTML, so it scrolls, filters, and shows document counts.

The sizing chain that makes it fill the window:

```css
html, body { margin: 0; height: 100%; }
#layout { display: flex; height: 100%; }
#plot-pane { flex: 1 1 auto; min-width: 0; }
#plot-pane > div, .plotly-graph-div { height: 100% !important; width: 100% !important; }
```

Plotly emits its graph wrapper with an inline `height:100%; width:100%`, which is why the
CSS needs `!important` and why `html`/`body` must have a definite height: without them,
`height:100%` resolves against an auto-height parent and collapses.

## Side panel

Built at runtime by `viz_template.py` from a small JSON array injected into the page, one
entry per topic:

```json
{"index": 3, "label": "Graph theory", "color": "#d62728", "size": 218,
 "annotation_index": 2}
```

| Control | Behaviour |
|---|---|
| Checkbox | shows/hides that topic's trace, and its centroid label |
| `All` / `None` | sets every checkbox |
| Filter box | hides rows whose label does not contain the text |
| `Dark` / `Light` | switches the Plotly `template` and the panel colours |
| `Equal aspect` / `Free aspect` | toggles `yaxis.scaleanchor` so the projection is not stretched |

Visibility is applied with `Plotly.restyle(gd, {visible: [...]})`, and the annotations are
re-applied with `Plotly.relayout` so a hidden topic loses its label too.

## Figure

One Plotly `Scatter` trace per topic, including the outlier topic `-1`:

| Property | Value |
|---|---|
| `mode` | `markers` |
| `marker.size` | `7` |
| `marker.opacity` | `0.75` |
| `marker.line` | width `0.5`, `rgba(0,0,0,0.3)` |
| `name` | topic label (drives the side panel) |
| `hoverinfo` | `text` |
| `showlegend` | `False` (the panel replaces it) |

Hover text per point:

```
<b>{title}</b>
Topic: {label}
Path: {file_path}
{key}: {value}        (one line per source metadata field, if any)
```

where `title` falls back to the file stem when the document has none. The trailing lines
come from the `info_fields` a [database source](sources.md) provided: up to six fields,
values truncated to 80 characters and HTML-escaped. A filesystem source has no metadata,
so its hover is unchanged.

### Image thumbnails

When the corpus contains images, a point that stands for an image shows a thumbnail of it
above the info lines. Plotly's native hover label cannot do this: it renders only a small
HTML subset (`b`, `br`, `i`, `em`, `sup`, `sub`, `span`), and images on hover exist only as
a Dash component. So the whole tooltip becomes a plain-DOM card (`#hovercard`) drawn on
`plotly_hover`, and the native label is turned off with `hoverinfo="none"`. `hoverinfo`
`"none"` still fires hover events, unlike `"skip"`, which suppresses them too.

- Detection is by file type, taken from the suffix `load_all_embeddings` returns
  (`thumbnails.IMAGE_SUFFIXES`, which extends the default image globs with `gif`).
- Each image is downscaled with Pillow to `thumbnail_size` on its longest edge and
  embedded as a base64 WebP `data:` URI in the trace's `customdata`, so the map stays a
  single self-contained file. Plotly escapes the `/` in that URI when it serialises the
  figure; the browser decodes it back.
- The card is positioned from the hovered point's pixel coordinates and clamped inside the
  plot pane. Points that are not images show only the info lines.
- Cost is small next to the embedded plotly.js: a local photo set measured about 2.8 KB
  per image at 160 px, so a few hundred KB for a typical folder and under 3 MB for a
  thousand images, against a ~5 MB baseline.
- A missing or unreadable image is logged and simply loses its thumbnail; the map is still
  written. `visualization.thumbnails = false` skips thumbnail generation entirely, and a
  text-only corpus is unchanged.

### Centroid labels

Each topic with **at least `visualization.min_label_size` documents** (default `15`) gets
a text annotation at the centroid of its points, with an arrow:

```python
{"x": cx, "y": cy, "text": f"<b>{label}</b>", "showarrow": True, "arrowhead": 2,
 "arrowsize": 1, "arrowwidth": 1.5, "arrowcolor": "#555", "ax": 0, "ay": -25,
 "font": {"size": 11, "color": "#222"},
 "bgcolor": "rgba(255,255,255,0.8)", "borderpad": 4}
```

The threshold exists because a corpus can produce dozens of topics: one local run went
from 85 overlapping labels to 15 without the small topics losing anything, since they
remain visible, hoverable, and togglable in the side panel. Set
`min_label_size = 0` to label every topic, or a very large value to label none.

### Colors

A fixed 20-color palette (`_generate_colors()`), cycling when there are more topics than
colors. With more than 20 topics some colors repeat, so **color alone does not identify a
topic**; use the side panel (which pairs each swatch with its label) or the hover text.
The outlier topic is drawn like any other, first in the palette order.

### Axes

```python
layout.title = {"text": "Topic Map", "x": 0.01, "xanchor": "left", "font": {"size": 16}}
layout.margin = {"l": 8, "r": 8, "t": 40, "b": 8}
layout.autosize = True
layout.hovermode = "closest"
layout.template = "plotly_white"
xaxis / yaxis: showticklabels=False, title=""
```

No explicit `width` or `height`: the graph sizes itself from the viewport, and Plotly is
configured with `responsive: true` so it re-fits on window resize. Tick labels and axis
titles are hidden because the projection has no interpretable units.

## Output

`plotly.io.to_html(..., full_html=False, include_plotlyjs=True, div_id="graph")` produces
the graph fragment, which `render_html` embeds in the page template. Plotly.js is
embedded, so the file opens offline with no CDN, no server, and no Python. A local map
was about 5 MB, dominated by the bundled Plotly.js library.

The path is `visualization.output` from `config.toml`, or `--output` on the command line;
it is expanded and resolved to an absolute path before writing. Open it with:

```bash
xdg-open topic_map.html      # Linux
open topic_map.html          # macOS
```

Beyond the panel controls, the Plotly modebar still offers pan, zoom, autoscale/reset and
download-as-PNG, and `scrollZoom` is enabled. Lasso and box select are removed in
`render_html()`.

## Rebuilding

```bash
uv run corpus-atlas visualize                 # cluster + project + write
uv run corpus-atlas visualize -o map.html      # separate output file
uv run corpus-atlas visualize --skip-llm       # keyword labels instead of LLM labels
```

`visualize` re-runs clustering before projecting. Topic assignments are not stored in the
database, so a `visualize` run must be given the same `topic_modeling.*` parameters as
the `topics` run whose labels you are reusing.
