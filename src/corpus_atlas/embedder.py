from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage
    from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self._device = device
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            # Imported here: sentence-transformers pulls in torch, which costs
            # seconds to import and is only needed once a model is actually used.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    def load(self) -> Embedder:
        _ = self.model
        return self

    @property
    def dimensions(self) -> int:
        dimension = self.model.get_embedding_dimension()
        if dimension is None:
            raise RuntimeError(f"{self.model_name} reports no embedding dimension")
        return dimension

    def embed(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def embed_images(
        self,
        images: list[PILImage],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode images with the same model, for image-modality profiles.

        CLIP-family models dispatch on the input type, so this is the image counterpart
        of :meth:`embed` and yields vectors in the same space (L2-normalized, float32).
        """
        return self.model.encode(
            images,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
