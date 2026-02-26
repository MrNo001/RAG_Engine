import pickle
from pathlib import Path

from lexisearch.bm25.index import BM25Index


def save_bm25_index(index: BM25Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(index, f)


def load_bm25_index(path: Path) -> BM25Index:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, BM25Index):
        raise TypeError(f"Unexpected object in {path}: {type(obj)}")
    return obj

