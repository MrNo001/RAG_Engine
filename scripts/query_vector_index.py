import os
from pathlib import Path

from lexisearch.vector.config import EmbedderConfig
from lexisearch.vector.embedder import SentenceTransformerEmbedder
from lexisearch.vector.query import query_index_text
from lexisearch.vector.storage import load_vector_index


def main() -> None:
    index_path = Path(os.getenv("VECTOR_INDEX_PATH", "data/vector_index.pkl"))
    query_text = os.getenv("QUERY", "What is photographic film?")
    top_k = int(os.getenv("TOP_K", "10"))
    preview_chars = int(os.getenv("PREVIEW_CHARS", "220"))

    embedder_config = EmbedderConfig(
        model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", "32")),
        normalize_embeddings=os.getenv("NORMALIZE_EMBEDDINGS", "1").lower() in {"1", "true", "yes"},
    )
    embedder = SentenceTransformerEmbedder(embedder_config)

    index = load_vector_index(index_path)
    hits = query_index_text(index, embedder=embedder, query_text=query_text, top_k=top_k)

    print(f"Loaded vector index from {index_path}")
    print(f"Query: {query_text!r}\n")
    for passage, score in hits:
        preview = passage.text.replace("\n", " ")
        if preview_chars > 0 and len(preview) > preview_chars:
            preview = preview[:preview_chars] + "..."
        print(
            f"- score={score:.4f} title={passage.title!r} "
            f"doc_id={passage.doc_id!r} passage_id={passage.passage_id}"
        )
        print(f"  preview: {preview}")


if __name__ == "__main__":
    main()

