import numpy as np
from sentence_transformers import SentenceTransformer

from lexisearch.vector.config import EmbedderConfig


class SentenceTransformerEmbedder:
    def __init__(self, config: EmbedderConfig) -> None:
        self.config = config
        self.model = SentenceTransformer(config.model_name)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query_text: str) -> np.ndarray:
        vectors = self.encode_texts([query_text])
        return vectors[0]

