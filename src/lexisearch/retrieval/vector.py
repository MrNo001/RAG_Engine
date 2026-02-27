from dataclasses import dataclass
from pathlib import Path

from lexisearch.passages.models import Passage
from lexisearch.vector.config import EmbedderConfig
from lexisearch.vector.embedder import SentenceTransformerEmbedder
from lexisearch.vector.query import query_index_text
from lexisearch.vector.storage import load_vector_index


@dataclass(frozen=True)
class VectorRetrievalHit:
    passage: Passage
    score: float
    rank: int


class PickleVectorRetriever:
    """Reusable vector retriever backed by the local pickle index."""

    def __init__(self, *, index_path: Path, embedder_config: EmbedderConfig) -> None:
        self.index_path = index_path
        self.embedder_config = embedder_config
        self.index = load_vector_index(index_path)
        self.embedder = SentenceTransformerEmbedder(embedder_config)

    def retrieve(self, query_text: str, *, top_k: int = 10) -> list[VectorRetrievalHit]:
        hits = query_index_text(
            self.index,
            embedder=self.embedder,
            query_text=query_text,
            top_k=top_k,
        )
        return [
            VectorRetrievalHit(passage=passage, score=score, rank=rank)
            for rank, (passage, score) in enumerate(hits, start=1)
        ]
