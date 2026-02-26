import numpy as np


def top_k_by_dot(query_vector: np.ndarray, matrix: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    if top_k <= 0:
        return []
    if matrix.size == 0:
        return []

    scores = matrix @ query_vector
    ranked_idxs = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in ranked_idxs]

