# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

First public release.

### Added

- Pipeline that extracts text from a folder of PDFs, HTML pages and Markdown notes,
  embeds each document once, clusters with HDBSCAN, labels topics with TF-IDF keywords or
  a local instruction model, and renders an interactive 2D UMAP map.
- Semantic search and document similarity over the cached embeddings.
- Named profiles for several corpora, declared inline or as files in a `profiles/`
  directory.
- Declarative preprocessing rules applied before embedding, and an `inspect` command that
  shows the text one file contributes.
- Image corpora behind the `image` extra: BLIP captions, CLIP vectors, cross-modal text
  search, and thumbnails on the map's hover cards.
- `init-config` command that writes a commented configuration template.
- Packaging metadata for PyPI: SPDX license expression, project URLs, classifiers and
  keywords.

### Changed

- Distribution, command and configuration directory renamed to `corpusatlas`
  (`~/.config/corpusatlas/`), and the configuration environment variable to
  `CORPUSATLAS_CONFIG`.
- `README.md` install instructions target `pip install corpusatlas` rather than a
  repository checkout.

### Fixed

- Stale `doc/` links in the documentation and the example configuration.

[Unreleased]: https://github.com/apanoush/corpus-atlas/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/apanoush/corpus-atlas/releases/tag/v0.1.0
