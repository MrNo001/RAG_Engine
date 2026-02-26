import os
import time
from pathlib import Path

import numpy as np

from lexisearch.passages.io import read_passages_jsonl
from lexisearch.passages.models import Passage
from lexisearch.vector.config import EmbedderConfig
from lexisearch.vector.embedder import SentenceTransformerEmbedder
from lexisearch.vector.index import VectorIndex
from lexisearch.vector.performance import append_performance_record
from lexisearch.vector.storage import save_vector_index


def build_index_with_progress(passages: list[Passage], config: EmbedderConfig) -> VectorIndex:
    embedder = SentenceTransformerEmbedder(config)
    vectors_parts: list[np.ndarray] = []
    batch_size = max(1, config.batch_size)
    total = len(passages)
    next_report = 5

    batch_starts = range(0, len(passages), batch_size)
    for start in batch_starts:
        batch = passages[start : start + batch_size]
        vectors_parts.append(embedder.encode_texts([p.text for p in batch]))
        processed = min(start + len(batch), total)
        if total > 0:
            percent_done = (processed * 100) // total
            while percent_done >= next_report and next_report <= 100:
                print(f"Embedding progress: {next_report}% ({processed}/{total} passages)")
                next_report += 5

    if total == 0:
        print("Embedding progress: 100% (0/0 passages)")

    if vectors_parts:
        vectors = np.vstack(vectors_parts)
    else:
        vectors = np.empty((0, 0), dtype=np.float32)

    return VectorIndex(
        passages=passages,
        vectors=vectors,
        model_name=config.model_name,
        normalize_embeddings=config.normalize_embeddings,
    )


def main() -> None:
    total_start = time.perf_counter()
    passages_path = Path(os.getenv("PASSAGES_JSONL_PATH", "data/passages.jsonl"))
    index_path = Path(os.getenv("VECTOR_INDEX_PATH", "data/vector_index.pkl"))
    performance_path = Path(os.getenv("PERFORMANCE_PATH", "data/performance.txt"))

    config = EmbedderConfig(
        model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", "64")),
        normalize_embeddings=os.getenv("NORMALIZE_EMBEDDINGS", "1").lower() in {"1", "true", "yes"},
    )

    print(f"Loading passages from {passages_path}...")
    load_start = time.perf_counter()
    passages = read_passages_jsonl(passages_path)
    load_seconds = time.perf_counter() - load_start
    print(f"Loaded {len(passages)} passages")

    build_start = time.perf_counter()
    index = build_index_with_progress(passages, config)
    build_seconds = time.perf_counter() - build_start

    save_start = time.perf_counter()
    save_vector_index(index, index_path)
    save_seconds = time.perf_counter() - save_start
    total_seconds = time.perf_counter() - total_start

    append_performance_record(
        performance_path,
        implementation="local_pickle_vector_index",
        metadata={
            "passages": len(passages),
            "batch_size": config.batch_size,
            "model_name": config.model_name,
            "index_path": str(index_path),
        },
        metrics_seconds={
            "load_passages": load_seconds,
            "embed_and_build_index": build_seconds,
            "save_index": save_seconds,
            "total": total_seconds,
        },
    )

    print(f"Built vector index for {len(passages)} passages")
    print(f"Saved index to {index_path}")
    print(f"Embedding model: {config.model_name}")
    print(f"Total runtime: {total_seconds:.2f} seconds")
    print(f"Performance log appended to {performance_path}")


if __name__ == "__main__":
    main()

