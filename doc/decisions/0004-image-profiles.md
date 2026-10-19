# 0004: Image profiles

Status: accepted

## Context

The tool served text corpora only: every document was extracted to text, hashed, and
embedded with a sentence-transformer. A second use case appeared: an `art_references`
collection of images, where the interesting content is visual and there is no text to
extract, but the same outcomes are wanted (topics, a 2D map, similarity, search).

Three things block images today:

1. `extractor.extract_text` has no image branch, so a `.png` falls through to a
   best-effort UTF-8 read and yields binary noise.
2. `Embedder` encodes strings only; text models cannot embed pixels.
3. The content hash is computed over extracted text, which does not exist for an image,
   and `items.content_text` is `NOT NULL`.

Constraints carried over from the existing design: profiles already isolate a corpus into
its own database and map ([0001](0001-profiles-and-preprocessing.md)), the embedding
cache is the single substrate every feature reads ([architecture.md](../architecture.md)),
and the topic modeler already takes embeddings and text as two separate inputs
(`run_topic_modeling(embeddings, docs, ...)`).

## Decision

1. **Modality is a per-profile setting**, `[embedding].modality = "text" | "image"`,
   default `"text"`. Because each profile owns its database, the modality is a property
   of the whole corpus in that database, not of individual rows.
2. **Images are captioned, not just embedded.** A BLIP model turns each image into a
   short English caption, stored as `content_text`. The image itself is embedded with a
   CLIP image encoder. Clustering, the map, and `similar` use the image vectors; the
   TF-IDF keyword stage and the LLM labeling stage use the captions. This keeps
   `run_topic_modeling` unchanged.
3. **Multilingual CLIP, two encoders.** Images use `clip-ViT-B-32`; text uses
   `sentence-transformers/clip-ViT-B-32-multilingual-v1`, which maps 50+ languages into
   the same space as the image tower ([model card](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)).
   `search` therefore embeds the query with the text tower and ranks it against image
   vectors, which is cross-modal search.
4. **Change detection hashes the file bytes**, via a streamed CRC32, because the caption
   is derived and the file is the real content. The `items` `INSERT OR REPLACE` already
   cascades to the embedding row, so a changed image re-embeds without a schema change.
5. **A new dependency**: `sentence-transformers[image]` (Pillow and torchvision), with
   `torchvision` source-pinned to the `pytorch-cpu` index so it matches the CPU `torch`
   build already pinned in `pyproject.toml`.

## Rationale

- A per-profile flag is the smallest change that fits the existing isolation model: no
  new section, no per-row column, and text profiles are untouched.
- Captioning reuses the separation the topic modeler already has. The alternative,
  teaching the keyword and labeling stages to read something other than text, would have
  been a much larger change for no gain, and caption text is exactly what those stages
  expect.
- CLIP image embeddings keep `similar` meaningful (image-to-image) and make `search`
  cross-modal, instead of reducing images to their captions before they ever reach the
  vector store.

## Alternatives considered

- **Caption-only (no CLIP).** Caption each image and embed the caption with a text model.
  Simpler (one model, no image encoder) and the whole pipeline stays text. Rejected
  because `similar` would then compare captions rather than pictures, and the request was
  explicitly to model the images.
- **Zero-shot labels instead of captions.** Name each cluster from a curated label list
  embedded with the CLIP text tower. Lighter and deterministic, but requires maintaining
  a taxonomy and yields no per-document keywords. Rejected in favour of captions, which
  reuse the existing keyword and LLM path unchanged.
- **Environment markers for the backend (`cuXXX` on Linux, CPU elsewhere).** Simpler
  `uv sync`, but forces CUDA wheels on every Linux user and is a platform heuristic, not
  real GPU detection. Deferred to a separate change (see below).
- **A schema change to store a modality or a second vector per item.** Not needed while a
  profile is single-modality; today's `items` + `embeddings` shape is sufficient.

## Consequences

- An image profile runs two models per image (BLIP for the caption, CLIP for the vector).
  Captioning dominates CPU cost, so this suits hundreds of images more than tens of
  thousands.
- Cross-modal search quality is bounded by CLIP and by how well a text query matches a
  visual scene; captions only affect keywords and labels.
- Captions are English (BLIP), while queries may be in any of the multilingual tower's
  languages. This is fine for search, which uses the shared image/text space rather than
  the captions.
- GPU support is deliberately a follow-up: keep the CPU build as the default and add an
  opt-in accelerated extra, verifying first that an extra-scoped source can override the
  base CPU source.
