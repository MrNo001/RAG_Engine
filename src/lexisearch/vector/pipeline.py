from lexisearch.passages.models import Passage
from lexisearch.vector.config import EmbedderConfig
from lexisearch.vector.embedder import SentenceTransformerEmbedder
from lexisearch.vector.index import VectorIndex


def build_vector_index(
    passages: list[Passage],
    *,
    embedder_config: EmbedderConfig | None = None,
) -> VectorIndex:
    cfg = embedder_config or EmbedderConfig()
    embedder = SentenceTransformerEmbedder(cfg)
    texts = [p.text for p in passages]
    vectors = embedder.encode_texts(texts)
    return VectorIndex(
        passages=passages,
        vectors=vectors,
        model_name=cfg.model_name,
        normalize_embeddings=cfg.normalize_embeddings,
    )

