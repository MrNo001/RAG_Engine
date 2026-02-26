import os
from pathlib import Path

from lexisearch.bm25.config import BM25Config
from lexisearch.bm25.pipeline import build_bm25_index
from lexisearch.bm25.storage import save_bm25_index
from lexisearch.passages.io import read_passages_jsonl


def main() -> None:
    passages_path = Path(os.getenv("PASSAGES_JSONL_PATH", "data/passages.jsonl"))
    index_path = Path(os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl"))

    config = BM25Config(
        k1=float(os.getenv("BM25_K1", "1.5")),
        b=float(os.getenv("BM25_B", "0.75")),
    )

    passages = read_passages_jsonl(passages_path)
    index = build_bm25_index(passages, config=config)
    save_bm25_index(index, index_path)

    print(f"Built BM25 index for {len(passages)} passages")
    print(f"Saved index to {index_path}")


if __name__ == "__main__":
    main()

