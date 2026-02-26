from lexisearch.bm25.config import BM25Config
from lexisearch.bm25.index import BM25Index, build_index
from lexisearch.passages.models import Passage


def build_bm25_index(passages: list[Passage], config: BM25Config | None = None) -> BM25Index:
    cfg = config or BM25Config()
    return build_index(passages, cfg)

