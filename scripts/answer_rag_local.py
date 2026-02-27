import os
from datetime import datetime, timezone
from pathlib import Path

from lexisearch.bm25.storage import load_bm25_index
from lexisearch.llm.local_client import LocalModelClient, LocalModelConfig
from lexisearch.rag.answer import answer_question, answer_question_without_rag
from lexisearch.rerank.cross_encoder import CrossEncoderReranker
from lexisearch.retrieval.hybrid_rrf import RankedId, rrf_merge
from lexisearch.retrieval.vector import PickleVectorRetriever
from lexisearch.vector.config import EmbedderConfig


def write_comparison_result(
    *,
    output_path: Path,
    question: str,
    rag_answer: str,
    plain_answer: str,
    model_path: str,
    reranker_model: str,
    context_count: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    content = "\n".join(
        [
            f"[{timestamp}] RAG vs plain model comparison",
            f"question={question}",
            f"model_path={model_path}",
            f"reranker_model={reranker_model}",
            f"context_passages={context_count}",
            "",
            "=== WITH_RAG ===",
            rag_answer.strip(),
            "",
            "=== WITHOUT_RAG ===",
            plain_answer.strip(),
            "",
        ]
    )
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(content)


def main() -> None:
    bm25_path = Path(os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl"))
    vector_path = Path(os.getenv("VECTOR_INDEX_PATH", "data/vector_index.pkl"))
    question = os.getenv("QUERY", "What is photographic film?")
    bm25_k = int(os.getenv("BM25_K", "25"))
    vec_k = int(os.getenv("VEC_K", "25"))
    hybrid_k = int(os.getenv("HYBRID_K", "50"))
    rrf_k = int(os.getenv("RRF_K", "60"))
    rerank_top = int(os.getenv("RERANK_TOP", "5"))
    reranker_model = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    model_path = os.getenv("MODEL_PATH", r"C:\Users\Niko\Desktop\Qwen2.5-1.5B-Instruct")
    max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "512"))
    temperature = float(os.getenv("TEMPERATURE", "0.7"))
    top_p = float(os.getenv("TOP_P", "0.9"))
    output_path = Path(os.getenv("RAG_COMPARISON_OUTPUT_PATH", "data/rag_vs_plain.txt"))

    model_ref = Path(model_path)
    if not model_ref.exists():
        raise RuntimeError(f"MODEL_PATH does not exist: {model_path}")

    embedder_config = EmbedderConfig(
        model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", "32")),
        normalize_embeddings=os.getenv("NORMALIZE_EMBEDDINGS", "1").lower() in {"1", "true", "yes"},
    )

    bm25_index = load_bm25_index(bm25_path)
    vector_retriever = PickleVectorRetriever(index_path=vector_path, embedder_config=embedder_config)

    bm25_hits = bm25_index.query(question, top_k=bm25_k)
    vec_hits = vector_retriever.retrieve(question, top_k=vec_k)

    bm25_run = [RankedId(item_id=int(p.passage_id), rank=i) for i, (p, _s) in enumerate(bm25_hits, start=1)]
    vec_run = [RankedId(item_id=int(hit.passage.passage_id), rank=i) for i, hit in enumerate(vec_hits, start=1)]
    fused = rrf_merge(runs=[bm25_run, vec_run], rrf_k=rrf_k, top_k=hybrid_k)

    by_id = {int(p.passage_id): p for p, _s in bm25_hits}
    for hit in vec_hits:
        by_id[int(hit.passage.passage_id)] = hit.passage

    candidates = [by_id[passage_id] for passage_id, _score in fused if passage_id in by_id]

    reranker = CrossEncoderReranker(model_name=reranker_model)
    reranked = reranker.rerank(question, candidates, top_k=rerank_top)
    context_passages = [item.passage for item in reranked]

    llm = LocalModelClient(
        LocalModelConfig(
            model_path=model_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0.0,
        )
    )
    rag_answer = answer_question(llm=llm, question=question, passages=context_passages)
    plain_answer = answer_question_without_rag(llm=llm, question=question)
    write_comparison_result(
        output_path=output_path,
        question=question,
        rag_answer=rag_answer,
        plain_answer=plain_answer,
        model_path=model_path,
        reranker_model=reranker_model,
        context_count=len(context_passages),
    )

    print("=== RAG (Hybrid -> Rerank -> Local Qwen) ===")
    print(f"Question: {question!r}")
    print(f"Model path: {model_path}")
    print(f"Reranker: {reranker_model}\n")
    print("--- WITH_RAG ---")
    print(rag_answer)
    print("\n--- WITHOUT_RAG ---")
    print(plain_answer)
    print(f"\nComparison written to: {output_path}")


if __name__ == "__main__":
    main()
