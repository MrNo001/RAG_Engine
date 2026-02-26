from dataclasses import dataclass


@dataclass(frozen=True)
class EmbedderConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32
    normalize_embeddings: bool = True

