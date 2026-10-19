# Preprocessing

Preprocessing turns extracted text into the text that is actually stored, embedded and
clustered. It runs between extraction and the content hash, so the cleaning is
declarative, per file type, and cache-aware.

## Where it runs

```
file -> extractor.extract_text() -> preprocess(text, extension) -> hash -> store -> embed
```

The hash at the end covers the **processed** text. Editing a rule therefore invalidates
the affected documents and triggers re-embedding; it can never silently reuse vectors
computed from text that a rule has since changed.

## Configuration

Rules are an ordered list of steps under `preprocess.steps`, optionally overridden per
file extension under `preprocess.by_type`. Both live in `config.toml` and, like every
other section, can be set per profile.

```toml
[preprocess]
steps = [
  { op = "strip_frontmatter" },
  { op = "take_section",
    start = "(?im)^\\s*abstract\\b",
    stop  = "(?im)^\\s*1?\\.?\\s*introduction\\b",
    on_missing = "keep" },
  { op = "drop_to_end", start = "(?im)^\\s*(references|bibliography)\\b" },
  { op = "regex_replace", pattern = "\\s+", replacement = " " },
  { op = "truncate", max_chars = 4000 },
]

[preprocess.by_type]
# PDFs get the section extraction above; Markdown only gets frontmatter stripped.
md = [ { op = "strip_frontmatter" } ]
```

Steps run top to bottom. A step may return "drop this document", which short-circuits the
rest.

## Ops

| Op | Keys | Behaviour |
|---|---|---|
| `strip_frontmatter` | none | Remove a leading YAML frontmatter block delimited by `---`. Extraction already does this for Markdown, so this is a safety net. |
| `keep_abstract` | `on_missing`, optional `start`, `stop` | Keep only the abstract. Recognises English (`Abstract`) and French (`Résumé`/`Resume`) headings and stops at the introduction, a keyword list, a references block, or the first numbered/roman section heading. |
| `take_section` | `start` (required), `stop`, `on_missing` | Keep the text **after** the `start` match and **before** the `stop` match (or to the end). Both regexes are searched, so the matched headings are excluded from the result. |
| `drop_to_end` | `start` (required) | Remove everything from the `start` match to the end. No-op when `start` is not found. |
| `regex_replace` | `pattern` (required), `replacement` | `re.sub` over the whole text. `replacement` defaults to the empty string. |
| `truncate` | `max_chars` (required, positive int) | Keep the first `max_chars` characters. |

`take_section.on_missing` decides what happens when `start` is not found:

- `keep` (default): leave the text unchanged, so the document is processed as-is.
- `drop`: discard the document entirely.

`keep_abstract.on_missing` works the same way but **defaults to `drop`**: if a document has
no abstract, keeping the whole paper contradicts the intent, so it is discarded. Set it to
`keep` to fall back to the full text instead.

### Keeping only the abstract

`keep_abstract` is the purpose-built version of section extraction for papers. Configure it
under the extension you want it to apply to, so it does not run over notes and other prose
that legitimately has no abstract:

```toml
[preprocess.by_type]
pdf = [
  { op = "keep_abstract", on_missing = "drop" },
  { op = "regex_replace", pattern = "\\s+", replacement = " " },
]
```

It ignores a section titled "Abstract Algebra", stops before `Keywords`, `Index Terms`,
`Mots-clés`, `CCS Concepts`, `ACM Reference Format`, the introduction, and any numbered or
roman-numeral heading, and accepts an inline form such as `Abstract: text...`. `start` and
`stop` can override the built-in patterns when a corpus uses different headings.

## Validation

Rules are validated **once**, when the run starts, not per document. A malformed rule
fails fast with a message naming the offending step:

- unknown `op`
- missing required key (`start`, `pattern`, `max_chars`)
- an invalid regular expression
- `on_missing` other than `keep` or `drop`
- `max_chars` that is not a positive integer

```
Invalid preprocessing rule: preprocess.steps[1]: invalid regex for 'start': missing ), unterminated subpattern
```

## Tuning with `inspect`

Abstract extraction is heuristic: PDF text extraction is lossy and headings vary. Use
`inspect` to see exactly what a rule produces for one file, without touching the
database:

```bash
uv run corpus-atlas inspect ~/papers/smith2024.pdf -p papers
```

```
smith2024.pdf  title='On Widget Deformation'  raw 41822 chars -> processed 1187 chars  (papers)

 We study the deformation of widgets under load. ...
```

When a rule drops the document, `inspect` says so. `extract` reports the count of dropped
documents in its summary line, and `info` shows what actually landed in the database.

## Why this helps beyond cleanliness

Extracting an abstract is also a fix for embedding truncation. `all-MiniLM-L6-v2` silently
truncates its input at 256 word pieces, so an entire paper is
effectively represented by its opening section. An abstract is short enough to survive
intact, which improves both the topic model and retrieval quality for papers.
