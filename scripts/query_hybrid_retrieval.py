import os
from pathlib import Path

from lexisearch.bm25.storage import load_bm25_index
from lexisearch.retrieval.hybrid_rrf import RankedId, rrf_merge
from lexisearch.retrieval.vector import PickleVectorRetriever
from lexisearch.vector.config import EmbedderConfig


def main() -> None:
    bm25_path = Path(os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl"))
    vector_path = Path(os.getenv("VECTOR_INDEX_PATH", "data/vector_index.pkl"))
    query_text = os.getenv("QUERY", "What is photographic film?")
    bm25_k = int(os.getenv("BM25_K", "25"))
    vec_k = int(os.getenv("VEC_K", "25"))
    hybrid_k = int(os.getenv("HYBRID_K", "50"))
    rrf_k = int(os.getenv("RRF_K", "60"))
    preview_chars = int(os.getenv("PREVIEW_CHARS", "220"))

    embedder_config = EmbedderConfig(
        model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", "32")),
        normalize_embeddings=os.getenv("NORMALIZE_EMBEDDINGS", "1").lower() in {"1", "true", "yes"},
    )

    bm25_index = load_bm25_index(bm25_path)
    vector_retriever = PickleVectorRetriever(index_path=vector_path, embedder_config=embedder_config)

    bm25_hits = bm25_index.query(query_text, top_k=bm25_k)
    vec_hits = vector_retriever.retrieve(query_text, top_k=vec_k)

    bm25_run = [RankedId(item_id=int(p.passage_id), rank=i) for i, (p, _s) in enumerate(bm25_hits, start=1)]
    vec_run = [RankedId(item_id=int(hit.passage.passage_id), rank=i) for i, hit in enumerate(vec_hits, start=1)]

    fused = rrf_merge(runs=[bm25_run, vec_run], rrf_k=rrf_k, top_k=hybrid_k)

    by_id = {int(p.passage_id): p for p, _s in bm25_hits}
    for hit in vec_hits:
        by_id[int(hit.passage.passage_id)] = hit.passage

    print("=== Hybrid Retrieval (BM25 + Vector via RRF) ===")
    print(f"Query: {query_text!r}")
    print(f"BM25 index: {bm25_path}")
    print(f"Vector index: {vector_path}")
    print(f"RRF params: rrf_k={rrf_k}, top_k={hybrid_k}\n")

    for passage_id, fused_score in fused:
        passage = by_id.get(passage_id)
        if passage is None:
            continue
        preview = passage.text.replace("\n", " ")
        if preview_chars > 0 and len(preview) > preview_chars:
            preview = preview[:preview_chars] + "..."
        print(
            f"- fused={fused_score:.4f} title={passage.title!r} "
            f"doc_id={passage.doc_id!r} passage_id={passage.passage_id}"
        )
        print(f"  preview: {preview}")


if __name__ == "__main__":
    main()
