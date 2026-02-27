import os
from pathlib import Path

from lexisearch.bm25.config import BM25Config
from lexisearch.bm25.pipeline import build_bm25_index
from lexisearch.bm25.storage import save_bm25_index
from lexisearch.datasets.io import write_jsonl
from lexisearch.datasets.techqa import load_examples, to_documents
from lexisearch.passages.config import PassageBuildConfig
from lexisearch.passages.pipeline import build_passage_artifact
from lexisearch.vector.config import EmbedderConfig
from lexisearch.vector.pipeline import build_vector_index
from lexisearch.vector.storage import save_vector_index


def main() -> None:
    split = os.getenv("TECHQA_SPLIT", "train")
    sample_n = int(os.getenv("TECHQA_SAMPLE_N", "0"))

    docs_path = Path(os.getenv("TECHQA_DOCS_PATH", "data/techqa_documents.jsonl"))
    passages_path = Path(os.getenv("TECHQA_PASSAGES_PATH", "data/techqa_passages.jsonl"))
    bm25_path = Path(os.getenv("TECHQA_BM25_INDEX_PATH", "data/techqa_bm25_index.pkl"))
    vector_path = Path(os.getenv("TECHQA_VECTOR_INDEX_PATH", "data/techqa_vector_index.pkl"))

    print(f"Loading tech-qa split={split!r}...")
    examples = load_examples(split)
    if sample_n > 0:
        examples = examples[:sample_n]
    print(f"Loaded {len(examples)} examples")

    docs = to_documents(examples, split=split)
    write_jsonl(docs, docs_path)
    print(f"Wrote documents to {docs_path}")

    passage_cfg = PassageBuildConfig(
        input_path=docs_path,
        output_path=passages_path,
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        max_chunks_per_doc=int(os.getenv("MAX_CHUNKS_PER_DOC", "12")),
        docs_limit=None,
        strict_validation=os.getenv("STRICT_VALIDATION", "").lower() in {"1", "true", "yes"},
    )
    passages = build_passage_artifact(passage_cfg)
    print(f"Wrote {len(passages)} passages to {passages_path}")

    bm25_cfg = BM25Config(
        k1=float(os.getenv("BM25_K1", "1.5")),
        b=float(os.getenv("BM25_B", "0.75")),
    )
    bm25_index = build_bm25_index(passages, config=bm25_cfg)
    save_bm25_index(bm25_index, bm25_path)
    print(f"Saved BM25 index to {bm25_path}")

    vector_cfg = EmbedderConfig(
        model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", "64")),
        normalize_embeddings=os.getenv("NORMALIZE_EMBEDDINGS", "1").lower() in {"1", "true", "yes"},
    )
    vector_index = build_vector_index(passages, embedder_config=vector_cfg)
    save_vector_index(vector_index, vector_path)
    print(f"Saved vector index to {vector_path}")


if __name__ == "__main__":
    main()
