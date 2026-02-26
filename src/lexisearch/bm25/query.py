from lexisearch.bm25.index import BM25Index
from lexisearch.passages.models import Passage


def query_index(index: BM25Index, query_text: str, *, top_k: int = 10) -> list[tuple[Passage, float]]:
    """Query a pre-built BM25 index without rebuilding it."""
    return index.query(query_text, top_k=top_k)

