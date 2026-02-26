import os
import time
from pathlib import Path

import numpy as np
try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm
except ImportError as exc:
    raise RuntimeError(
        "qdrant-client is required for this script. Install with: pip install qdrant-client"
    ) from exc

from lexisearch.passages.io import read_passages_jsonl
from lexisearch.passages.models import Passage
from lexisearch.vector.config import EmbedderConfig
from lexisearch.vector.embedder import SentenceTransformerEmbedder
from lexisearch.vector.performance import append_performance_record


def wait_for_qdrant(client: QdrantClient, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            client.get_collections()
            return
        except Exception as exc:  # noqa: BLE001 - infra readiness probe
            last_error = exc
            time.sleep(0.5)
    raise RuntimeError("Qdrant was not ready before timeout") from last_error


def recreate_collection(client: QdrantClient, *, collection: str, dim: int) -> None:
    if client.collection_exists(collection_name=collection):
        client.delete_collection(collection_name=collection)
    client.create_collection(
        collection_name=collection,
        vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
    )


def _to_point(passage: Passage, vector: np.ndarray) -> qm.PointStruct:
    return qm.PointStruct(
        id=int(passage.passage_id),
        vector=vector.astype(np.float32).tolist(),
        payload={
            "passage_id": int(passage.passage_id),
            "doc_id": passage.doc_id,
            "title": passage.title,
            "url": passage.url,
            "source": passage.source,
            "chunk_index": int(passage.chunk_index),
            "text": passage.text,
        },
    )


def main() -> None:
    total_start = time.perf_counter()
    passages_path = Path(os.getenv("PASSAGES_JSONL_PATH", "data/passages.jsonl"))
    performance_path = Path(os.getenv("PERFORMANCE_PATH", "data/performance.txt"))

    host = os.getenv("QDRANT_HOST", "localhost")
    port = int(os.getenv("QDRANT_PORT", "6333"))
    collection = os.getenv("QDRANT_COLLECTION", "lexisearch_passages")
    timeout_s = float(os.getenv("QDRANT_TIMEOUT_SECONDS", "30"))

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

    qdrant_ready_start = time.perf_counter()
    client = QdrantClient(host=host, port=port, prefer_grpc=False)
    wait_for_qdrant(client, timeout_s=timeout_s)
    qdrant_ready_seconds = time.perf_counter() - qdrant_ready_start

    total = len(passages)
    if total == 0:
        append_performance_record(
            performance_path,
            implementation="qdrant_vector_index",
            metadata={
                "passages": 0,
                "batch_size": config.batch_size,
                "model_name": config.model_name,
                "qdrant_host": host,
                "qdrant_port": port,
                "qdrant_collection": collection,
            },
            metrics_seconds={
                "load_passages": load_seconds,
                "qdrant_ready": qdrant_ready_seconds,
                "embed": 0.0,
                "upsert": 0.0,
                "total": time.perf_counter() - total_start,
            },
        )
        print("No passages found; skipping collection build.")
        print(f"Performance log appended to {performance_path}")
        return

    embedder = SentenceTransformerEmbedder(config)
    batch_size = max(1, config.batch_size)
    next_report = 5
    embed_seconds = 0.0
    upsert_seconds = 0.0

    first_batch = passages[:batch_size]
    first_texts = [p.text for p in first_batch]

    embed_start = time.perf_counter()
    first_vectors = embedder.encode_texts(first_texts)
    embed_seconds += time.perf_counter() - embed_start
    dim = int(first_vectors.shape[1])

    collection_start = time.perf_counter()
    recreate_collection(client, collection=collection, dim=dim)
    collection_seconds = time.perf_counter() - collection_start

    upsert_start = time.perf_counter()
    first_points = [_to_point(passage, first_vectors[i]) for i, passage in enumerate(first_batch)]
    client.upsert(collection_name=collection, points=first_points)
    upsert_seconds += time.perf_counter() - upsert_start

    processed = len(first_batch)
    percent_done = (processed * 100) // total
    while percent_done >= next_report and next_report <= 100:
        print(f"Qdrant indexing progress: {next_report}% ({processed}/{total} passages)")
        next_report += 5

    for start in range(batch_size, total, batch_size):
        batch = passages[start : start + batch_size]
        texts = [p.text for p in batch]

        embed_start = time.perf_counter()
        vectors = embedder.encode_texts(texts)
        embed_seconds += time.perf_counter() - embed_start

        upsert_start = time.perf_counter()
        points = [_to_point(passage, vectors[i]) for i, passage in enumerate(batch)]
        client.upsert(collection_name=collection, points=points)
        upsert_seconds += time.perf_counter() - upsert_start

        processed = min(start + len(batch), total)
        percent_done = (processed * 100) // total
        while percent_done >= next_report and next_report <= 100:
            print(f"Qdrant indexing progress: {next_report}% ({processed}/{total} passages)")
            next_report += 5

    total_seconds = time.perf_counter() - total_start
    append_performance_record(
        performance_path,
        implementation="qdrant_vector_index",
        metadata={
            "passages": len(passages),
            "batch_size": config.batch_size,
            "model_name": config.model_name,
            "qdrant_host": host,
            "qdrant_port": port,
            "qdrant_collection": collection,
        },
        metrics_seconds={
            "load_passages": load_seconds,
            "qdrant_ready": qdrant_ready_seconds,
            "collection_setup": collection_seconds,
            "embed": embed_seconds,
            "upsert": upsert_seconds,
            "total": total_seconds,
        },
    )

    print(f"Built Qdrant vector index for {len(passages)} passages")
    print(f"Collection: {collection} @ http://{host}:{port}")
    print(f"Embedding model: {config.model_name}")
    print(f"Total runtime: {total_seconds:.2f} seconds")
    print(f"Performance log appended to {performance_path}")
    print("Note: embeddings are still computed by sentence-transformers; Qdrant stores/searches vectors.")


if __name__ == "__main__":
    main()
