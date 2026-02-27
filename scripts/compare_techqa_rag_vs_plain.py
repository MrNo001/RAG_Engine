import os
from pathlib import Path

from lexisearch.bm25.storage import load_bm25_index
from lexisearch.datasets.techqa import load_examples
from lexisearch.llm.local_client import LocalModelClient, LocalModelConfig
from lexisearch.rag.answer import answer_question, answer_question_without_rag
from lexisearch.rerank.cross_encoder import CrossEncoderReranker
from lexisearch.retrieval.hybrid_rrf import RankedId, rrf_merge
from lexisearch.retrieval.vector import PickleVectorRetriever
from lexisearch.vector.config import EmbedderConfig


def main() -> None:
    qa_split = os.getenv("TECHQA_QA_SPLIT", "validation")
    qa_index = int(os.getenv("TECHQA_QA_INDEX", "0"))

    bm25_path = Path(os.getenv("TECHQA_BM25_INDEX_PATH", "data/techqa_bm25_index.pkl"))
    vector_path = Path(os.getenv("TECHQA_VECTOR_INDEX_PATH", "data/techqa_vector_index.pkl"))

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

    print(f"[1/7] Loading Tech-QA examples from split={qa_split!r}...")
    examples = load_examples(qa_split)
    if not examples:
        raise RuntimeError(f"No examples found for split {qa_split!r}")
    if qa_index < 0 or qa_index >= len(examples):
        raise IndexError(f"TECHQA_QA_INDEX out of range: {qa_index}, split size={len(examples)}")
    print(f"[1/7] Loaded {len(examples)} examples")

    selected = examples[qa_index]
    question = selected.question
    expected_answer = selected.answer
    print(f"[2/7] Selected example_id={selected.example_id!r} at index={qa_index}")

    print(f"[3/7] Loading BM25 index from {bm25_path}...")
    bm25_index = load_bm25_index(bm25_path)
    print(f"[3/7] BM25 index loaded")
    embedder_config = EmbedderConfig(
        model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", "32")),
        normalize_embeddings=os.getenv("NORMALIZE_EMBEDDINGS", "1").lower() in {"1", "true", "yes"},
    )
    print(f"[4/7] Loading vector index from {vector_path} and initializing embedder...")
    vector_retriever = PickleVectorRetriever(index_path=vector_path, embedder_config=embedder_config)
    print(f"[4/7] Vector retriever ready")

    print("[5/7] Running BM25 + vector retrieval and RRF fusion...")
    bm25_hits = bm25_index.query(question, top_k=bm25_k)
    vec_hits = vector_retriever.retrieve(question, top_k=vec_k)
    bm25_run = [RankedId(item_id=int(p.passage_id), rank=i) for i, (p, _s) in enumerate(bm25_hits, start=1)]
    vec_run = [RankedId(item_id=int(hit.passage.passage_id), rank=i) for i, hit in enumerate(vec_hits, start=1)]
    fused = rrf_merge(runs=[bm25_run, vec_run], rrf_k=rrf_k, top_k=hybrid_k)
    print(
        f"[5/7] Retrieval done: bm25_hits={len(bm25_hits)} vec_hits={len(vec_hits)} "
        f"fused={len(fused)}"
    )

    by_id = {int(p.passage_id): p for p, _s in bm25_hits}
    for hit in vec_hits:
        by_id[int(hit.passage.passage_id)] = hit.passage
    candidates = [by_id[passage_id] for passage_id, _score in fused if passage_id in by_id]
    print(f"[6/7] Reranking {len(candidates)} candidates with model={reranker_model!r}...")

    reranker = CrossEncoderReranker(model_name=reranker_model)
    reranked = reranker.rerank(question, candidates, top_k=rerank_top)
    context_passages = [item.passage for item in reranked]
    print(f"[6/7] Rerank complete: context_passages={len(context_passages)}")

    print(f"[7/7] Loading local LLM from {model_path}...")
    llm = LocalModelClient(
        LocalModelConfig(
            model_path=model_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0.0,
        )
    )
    print("[7/7] Generating RAG answer...")
    rag_answer = answer_question(llm=llm, question=question, passages=context_passages)
    print("[7/7] Generating plain-model answer...")
    plain_answer = answer_question_without_rag(llm=llm, question=question)
    print("[7/7] Answer generation complete")

    print("=== Tech-QA RAG vs Plain Comparison ===")
    print(f"Split: {qa_split}  index: {qa_index}  example_id: {selected.example_id}")
    print(f"\nQuestion:\n{question}\n")
    print("Dataset answer:")
    print(expected_answer)
    print("\nRAG answer:")
    print(rag_answer)
    print("\nPlain model answer:")
    print(plain_answer)


if __name__ == "__main__":
    main()
