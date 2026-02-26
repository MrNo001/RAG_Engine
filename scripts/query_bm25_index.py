import os
from pathlib import Path

from lexisearch.bm25.query import query_index
from lexisearch.bm25.storage import load_bm25_index


def main() -> None:
    index_path = Path(os.getenv("BM25_INDEX_PATH", "data/bm25_index.pkl"))
    query_text = os.getenv("QUERY", "What is photographic film?")
    top_k = int(os.getenv("TOP_K", "10"))
    preview_chars = int(os.getenv("PREVIEW_CHARS", "220"))

    index = load_bm25_index(index_path)
    hits = query_index(index, query_text, top_k=top_k)

    print(f"Loaded index from {index_path}")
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

