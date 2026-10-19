# 0006: Image thumbnails on map hover

Status: accepted

## Context

[Image profiles](0004-image-profiles.md) put a point on the map for every image. The hover
text names the file and topic, but a name is a weak handle on a picture: the user asked to
see the image itself on hover.

The obstacle is Plotly. Its hover label renders only a small HTML subset (`b`, `br`, `i`,
`em`, `sup`, `sub`, `span`), so an `<img>` is stripped. Images on hover shipped only as a
Dash component (`dcc.Tooltip`), which does not apply to the self-contained HTML file this
project emits ([Plotly community](https://community.plotly.com/t/displaying-image-on-point-hover-in-plotly/9223),
[plotly.js #1323](https://github.com/plotly/plotly.js/issues/1323)).

Constraints: the map must stay a single file that opens offline (the embedded plotly.js
bundle is already ~5 MB), and a text-only corpus must be unaffected.

## Decision

1. **Draw the tooltip ourselves when images are present.** The native label is turned off
   with `hoverinfo="none"` and a floating `#hovercard` is built on `plotly_hover`. Per
   [plotly.js #5516](https://github.com/plotly/plotly.js/issues/5516), `"none"` hides the
   label but still fires hover events, unlike `"skip"`. The card carries both the thumbnail
   and the same info lines the native label showed.
2. **Embed the image as a base64 WebP data URI** in the trace's `customdata`, so the page
   remains self-contained and portable. Each thumbnail is downscaled with Pillow (already a
   dependency) to `visualization.thumbnail_size` (default 160 px) on its longest edge.
3. **Detect images by file suffix**, from the `file_type` that `load_all_embeddings`
   already returns. No schema change and no dependence on the profile's modality.
4. **Two config keys**, `visualization.thumbnails` (default `true`) and
   `visualization.thumbnail_size` (default `160`). A corpus with no image files ignores
   both.

## Rationale

- A custom card is the only way to show an image in a static Plotly page, and routing all
  hover through it keeps a single, consistent tooltip rather than a card fighting the
  native label.
- Base64 keeps the offline, one-file guarantee that the rest of the page already relies on.
  Measured on real photos, a 160 px WebP thumbnail is about 2.8 KB, so a few hundred KB for
  a typical folder and under 3 MB for a thousand images, small next to the ~5 MB plotly.js
  baseline.
- Detection by suffix reuses data already loaded (`load_all_embeddings` returns the
  `file_type`), so nothing new has to be threaded through the pipeline.

## Alternatives considered

- **Reference the images by `file://` path.** Keeps the HTML tiny, but the map would only
  render on the machine holding the files at their original paths, breaking the portable,
  self-contained file. Rejected.
- **Show the thumbnail only in the side panel.** Simpler (no positioning code), but it
  detaches the image from the point the cursor is on, which is not what was asked.
- **A separate image card next to the native label.** Fewer changes to the info path, but
  two overlapping boxes on every image point. Rejected in favour of one card.
- **A `layout.images` overlay updated on hover.** This is the classic Plotly workaround,
  but it places the image inside the plot at data coordinates and drops the text, so it
  does not match "the regular info plus a thumbnail".

## Consequences

- A map built from images embeds one thumbnail per image, so the HTML grows roughly 3 KB
  per point at the default size. `thumbnail_size` and `thumbnails = false` bound it.
- Thumbnails are generated at `visualize` time by decoding every image once; this adds
  some seconds to the run for a few hundred images.
- A missing or unreadable image logs a warning and loses only its thumbnail.
- The custom card duplicates a little layout logic (pixel positioning, clamping) that
  Plotly would otherwise own; it is confined to `viz_template.py`.
