import pickle
from pathlib import Path

from lexisearch.vector.index import VectorIndex


def save_vector_index(index: VectorIndex, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(index, f)


def load_vector_index(path: Path) -> VectorIndex:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, VectorIndex):
        raise TypeError(f"Unexpected object in {path}: {type(obj)}")
    return obj

