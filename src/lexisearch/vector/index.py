from dataclasses import dataclass

import numpy as np

from lexisearch.passages.models import Passage
from lexisearch.vector.similarity import top_k_by_dot


@dataclass(frozen=True)
class VectorIndex:
    passages: list[Passage]
    vectors: np.ndarray
    model_name: str
    normalize_embeddings: bool

    def query_by_vector(self, query_vector: np.ndarray, *, top_k: int) -> list[tuple[Passage, float]]:
        hits = top_k_by_dot(query_vector, self.vectors, top_k=top_k)
        return [(self.passages[idx], score) for idx, score in hits]

