"""Image captioning for image-modality profiles.

An image has no text to extract, but every text stage downstream expects some: the
TF-IDF keyword step and the LLM labeling step both read ``content_text``. The captioner
produces that text, so an image corpus flows through the topic pipeline unchanged.

The image vectors themselves are not produced here: `embedder.Embedder` encodes the
images with CLIP. The caption is only the textual representation used for keywords and
labels, exactly as ``docs`` is a separate input from ``embeddings`` in
:func:`corpus_atlas.topic_modeler.run_topic_modeling`.

The captioner loads BLIP through its model classes rather than a ``pipeline`` task:
transformers 5 removed the ``image-to-text`` pipeline task, and the class API is stable
regardless of pipeline registries.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage
    from transformers import BlipForConditionalGeneration, BlipProcessor

#: Longest caption to generate. BLIP captions are short; the cap only bounds runaway
#: generation on unusual images.
CAPTION_MAX_NEW_TOKENS = 32


class Captioner:
    """A BLIP image-captioning model, loaded lazily on first use."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self._device = device
        self._processor: BlipProcessor | None = None
        self._model: BlipForConditionalGeneration | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        # Imported here: transformers pulls in torch, which costs seconds to import and
        # is only needed once an image is actually captioned.
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self._processor = BlipProcessor.from_pretrained(self.model_name)
        # Bound as Any: transformers decorates `PreTrainedModel.to`, which trips a type
        # checker into reading the decorator wrapper's signature instead of the method's.
        model: Any = BlipForConditionalGeneration.from_pretrained(self.model_name)
        model.to(self._device)
        self._model = model

    def load(self) -> Captioner:
        self._ensure_loaded()
        return self

    def caption(self, path: Path) -> str:
        """Return a one-line caption for the image at ``path``.

        The image is converted to RGB and its file handle is closed before the model
        runs, so a caption failure cannot leak the descriptor.
        """
        from PIL import Image

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        with Image.open(path) as opened:
            image: PILImage = opened.convert("RGB")

        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        output = self._model.generate(**inputs, max_new_tokens=CAPTION_MAX_NEW_TOKENS)
        return self._processor.decode(output[0], skip_special_tokens=True).strip()
