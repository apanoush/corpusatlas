"""HTML shell for the interactive topic map.

`visualize.render_html` substitutes four tokens (`__TITLE__`, `__TOPICS_JSON__`,
`__USE_CUSTOM_HOVER__`, `__GRAPH__`) in `TEMPLATE`. Plain token replacement is used
instead of `string.Template` because the JavaScript below contains `$` characters.

The page is a two-pane flex layout: the Plotly graph fills the left pane and a
scrollable side panel on the right replaces Plotly's built-in legend, which cannot
scroll and overflows once a corpus produces dozens of topics. The panel is built at
runtime from the injected topic list and drives `Plotly.restyle` /
`Plotly.relayout` for visibility, theme, and aspect.

When image documents are present (`__USE_CUSTOM_HOVER__` is `true`), Plotly's native
hover label is suppressed and a floating `#hovercard` is drawn instead. The native label
can only render a small HTML subset (`b`, `br`, `i`, `em`, `sup`, `sub`, `span`) and
therefore cannot show a thumbnail, so the card is plain DOM built on `plotly_hover` from
each point's `text` and `customdata` (the embedded image preview).
"""

from __future__ import annotations

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  html, body { margin: 0; padding: 0; height: 100%; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica,
      Arial, sans-serif;
    background: #fff;
  }
  #layout { display: flex; height: 100%; }

  #plot-pane { position: relative; flex: 1 1 auto; min-width: 0; height: 100%; }
  /* Plotly wraps the graph in its own div with an inline height:100%. */
  #plot-pane > div:not(#hovercard) { height: 100% !important; width: 100% !important; }
  .plotly-graph-div { height: 100% !important; width: 100% !important; }

  /* Floating hover card, drawn instead of Plotly's label when images are present. */
  #hovercard {
    position: absolute; display: none; z-index: 10; pointer-events: none;
    max-width: 240px; padding: 6px 8px; font-size: 12px; line-height: 1.4;
    background: rgba(255, 255, 255, 0.96); color: #222;
    border: 1px solid #d0d0d0; border-radius: 6px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18);
  }
  #hovercard img {
    display: block; max-width: 224px; max-height: 224px; width: auto; height: auto;
    border-radius: 4px; margin-bottom: 5px;
  }

  #panel {
    flex: 0 0 320px; width: 320px; height: 100%; box-sizing: border-box;
    overflow-y: auto; padding: 12px 14px; font-size: 13px;
    border-left: 1px solid #e4e4e4; background: #fafafa; color: #222;
  }
  #panel h1 { font-size: 15px; margin: 0 0 2px 0; }
  #summary { color: #777; font-size: 11px; margin-bottom: 10px; }
  #controls { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  #controls button {
    font: inherit; font-size: 12px; padding: 3px 9px; cursor: pointer;
    border: 1px solid #ccc; border-radius: 4px; background: #fff; color: #222;
  }
  #controls button:hover { background: #eee; }
  #filter {
    width: 100%; box-sizing: border-box; margin-bottom: 8px; padding: 4px 7px;
    font: inherit; font-size: 12px; border: 1px solid #ccc; border-radius: 4px;
  }
  .topic-row {
    display: flex; align-items: baseline; gap: 7px; padding: 2px 0; line-height: 1.35;
  }
  .topic-row input { margin: 0; flex: 0 0 auto; }
  .swatch {
    flex: 0 0 auto; width: 10px; height: 10px; border-radius: 2px;
    transform: translateY(-1px);
  }
  .topic-row .label { flex: 1 1 auto; }
  .topic-row .count {
    flex: 0 0 auto; color: #8a8a8a; font-variant-numeric: tabular-nums;
  }

  body.dark { background: #111; color: #ddd; }
  body.dark #panel { background: #1b1b1b; border-color: #333; color: #ddd; }
  body.dark #summary, body.dark .topic-row .count { color: #8f8f8f; }
  body.dark #controls button { background: #242424; color: #ddd; border-color: #444; }
  body.dark #controls button:hover { background: #303030; }
  body.dark #filter { background: #242424; color: #ddd; border-color: #444; }
  body.dark #hovercard {
    background: rgba(27, 27, 27, 0.97); color: #ddd; border-color: #444;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.6);
  }
</style>
</head>
<body>
<div id="layout">
  <main id="plot-pane">__GRAPH__<div id="hovercard"></div></main>
  <aside id="panel">
    <h1>__TITLE__</h1>
    <div id="summary"></div>
    <div id="controls">
      <button id="all" type="button">All</button>
      <button id="none" type="button">None</button>
      <button id="theme" type="button">Dark</button>
      <button id="aspect" type="button">Equal aspect</button>
    </div>
    <input id="filter" type="text" placeholder="Filter topics..." />
    <div id="topic-list"></div>
  </aside>
</div>
<script>
"use strict";
var TOPICS = __TOPICS_JSON__;
var USE_CUSTOM_HOVER = __USE_CUSTOM_HOVER__;
var gd = document.getElementById("graph");
var listEl = document.getElementById("topic-list");
var bySize = TOPICS.slice().sort(function (a, b) { return b.size - a.size; });

var totalDocs = TOPICS.reduce(function (sum, t) { return sum + t.size; }, 0);
document.getElementById("summary").textContent =
  TOPICS.length + " topics, " + totalDocs + " documents";

var rows = bySize.map(function (t) {
  var row = document.createElement("label");
  row.className = "topic-row";

  var cb = document.createElement("input");
  cb.type = "checkbox";
  cb.checked = true;
  cb.dataset.trace = String(t.index);
  cb.dataset.annotation = t.annotation_index === null ? "" : String(t.annotation_index);
  cb.dataset.label = t.label;

  var swatch = document.createElement("span");
  swatch.className = "swatch";
  swatch.style.background = t.color;

  var label = document.createElement("span");
  label.className = "label";
  label.textContent = t.label;

  var count = document.createElement("span");
  count.className = "count";
  count.textContent = String(t.size);

  row.appendChild(cb);
  row.appendChild(swatch);
  row.appendChild(label);
  row.appendChild(count);
  listEl.appendChild(row);
  return { row: row, cb: cb };
});

var baseLayout = JSON.parse(JSON.stringify(gd.layout));
var annVisible = (baseLayout.annotations || []).map(function () { return true; });
var dark = false;

function annotationStyle() {
  return dark
    ? { bgcolor: "rgba(0,0,0,0.55)", "font.color": "#eee" }
    : { bgcolor: "rgba(255,255,255,0.8)", "font.color": "#222" };
}

function annotationsForTheme() {
  var style = annotationStyle();
  return (baseLayout.annotations || []).map(function (a, i) {
    return Object.assign({}, a, style, { visible: annVisible[i] });
  });
}

// Full re-render, because changing `template` reliably repaints the whole figure only
// through Plotly.react (the same path newPlot uses); relayout does not always do it.
function applyTheme() {
  var layout = Object.assign({}, baseLayout, {
    template: dark ? "plotly_dark" : "plotly_white",
    annotations: annotationsForTheme(),
  });
  Plotly.react(gd, gd.data, layout);
}

function applyVisibility() {
  var visible = new Array(gd.data.length).fill(true);
  rows.forEach(function (r) {
    var trace = Number(r.cb.dataset.trace);
    visible[trace] = r.cb.checked;
    if (r.cb.dataset.annotation !== "") {
      annVisible[Number(r.cb.dataset.annotation)] = r.cb.checked;
    }
  });
  Plotly.restyle(gd, { visible: visible });
  Plotly.relayout(gd, { annotations: annotationsForTheme() });
}

listEl.addEventListener("change", applyVisibility);

document.getElementById("all").addEventListener("click", function () {
  rows.forEach(function (r) { r.cb.checked = true; });
  applyVisibility();
});

document.getElementById("none").addEventListener("click", function () {
  rows.forEach(function (r) { r.cb.checked = false; });
  applyVisibility();
});

document.getElementById("filter").addEventListener("input", function (e) {
  var q = e.target.value.toLowerCase();
  rows.forEach(function (r) {
    r.row.style.display =
      r.cb.dataset.label.toLowerCase().indexOf(q) === -1 ? "none" : "";
  });
});

document.getElementById("theme").addEventListener("click", function (e) {
  dark = !dark;
  document.body.classList.toggle("dark", dark);
  e.target.textContent = dark ? "Light" : "Dark";
  applyTheme();
});

var equalAspect = false;
document.getElementById("aspect").addEventListener("click", function (e) {
  equalAspect = !equalAspect;
  e.target.textContent = equalAspect ? "Free aspect" : "Equal aspect";
  Plotly.relayout(gd, {
    "yaxis.scaleanchor": equalAspect ? "x" : "",
    "yaxis.scaleratio": 1,
  });
});

// When image documents are present the native hover label is disabled and this card is
// drawn instead. Plotly's label only renders a small HTML subset and cannot show a
// thumbnail, whereas the card is plain DOM. It is positioned from the hovered point's
// pixel coordinates and clamped to the plot pane so it never runs off the edge.
if (USE_CUSTOM_HOVER) {
  var pane = document.getElementById("plot-pane");
  var hovercard = document.getElementById("hovercard");

  var hideCard = function () { hovercard.style.display = "none"; };

  var showCard = function (point) {
    var image = point.customdata;
    if (Array.isArray(image)) image = image[0];
    var info = point.text;
    if (info === undefined || info === null) {
      var texts = point.data && point.data.text;
      info = Array.isArray(texts) ? texts[point.pointNumber] : texts;
    }

    hovercard.innerHTML = "";
    if (image) {
      var img = document.createElement("img");
      img.src = image;
      hovercard.appendChild(img);
    }
    var body = document.createElement("div");
    body.innerHTML = info || "";
    hovercard.appendChild(body);
    hovercard.style.display = "block";

    var left = 14, top = 14;
    var xa = gd._fullLayout && gd._fullLayout.xaxis;
    var ya = gd._fullLayout && gd._fullLayout.yaxis;
    if (xa && ya) {
      left = xa.l2p(point.x) + xa._offset + 14;
      top = ya.l2p(point.y) + ya._offset + 14;
    }
    var w = hovercard.offsetWidth, h = hovercard.offsetHeight;
    if (left + w > pane.clientWidth) left = Math.max(4, left - w - 28);
    if (top + h > pane.clientHeight) top = Math.max(4, top - h - 28);
    hovercard.style.left = left + "px";
    hovercard.style.top = top + "px";
  };

  gd.on("plotly_hover", function (data) {
    if (data && data.points && data.points.length) showCard(data.points[0]);
  });
  gd.on("plotly_unhover", hideCard);
  pane.addEventListener("mouseleave", hideCard);
}
</script>
</body>
</html>
"""
