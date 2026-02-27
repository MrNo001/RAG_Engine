import os
from pathlib import Path

from lexisearch.vector.config import EmbedderConfig
from lexisearch.retrieval.vector import PickleVectorRetriever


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
    retriever = PickleVectorRetriever(index_path=index_path, embedder_config=embedder_config)
    hits = retriever.retrieve(query_text, top_k=top_k)

    print(f"Loaded vector index from {index_path}")
    print(f"Query: {query_text!r}\n")
    for hit in hits:
        passage = hit.passage
        preview = passage.text.replace("\n", " ")
        if preview_chars > 0 and len(preview) > preview_chars:
            preview = preview[:preview_chars] + "..."
        print(
            f"- rank={hit.rank} score={hit.score:.4f} title={passage.title!r} "
            f"doc_id={passage.doc_id!r} passage_id={passage.passage_id}"
        )
        print(f"  preview: {preview}")


if __name__ == "__main__":
    main()

