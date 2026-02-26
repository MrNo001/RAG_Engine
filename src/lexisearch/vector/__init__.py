"""Vector retrieval module (embeddings + similarity search)."""

from lexisearch.vector.config import EmbedderConfig
from lexisearch.vector.embedder import SentenceTransformerEmbedder
from lexisearch.vector.index import VectorIndex
from lexisearch.vector.pipeline import build_vector_index
from lexisearch.vector.query import query_index, query_index_text
from lexisearch.vector.storage import load_vector_index, save_vector_index

__all__ = [
    "EmbedderConfig",
    "SentenceTransformerEmbedder",
    "VectorIndex",
    "build_vector_index",
    "query_index",
    "query_index_text",
    "save_vector_index",
    "load_vector_index",
]

