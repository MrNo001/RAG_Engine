import numpy as np

from lexisearch.passages.models import Passage
from lexisearch.vector.embedder import SentenceTransformerEmbedder
from lexisearch.vector.index import VectorIndex


def query_index(index: VectorIndex, query_vector: np.ndarray, *, top_k: int = 10) -> list[tuple[Passage, float]]:
    return index.query_by_vector(query_vector, top_k=top_k)


def query_index_text(
    index: VectorIndex,
    *,
    embedder: SentenceTransformerEmbedder,
    query_text: str,
    top_k: int = 10,
) -> list[tuple[Passage, float]]:
    query_vector = embedder.encode_query(query_text)
    return query_index(index, query_vector, top_k=top_k)

