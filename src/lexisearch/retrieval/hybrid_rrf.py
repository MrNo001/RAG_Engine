from dataclasses import dataclass


@dataclass(frozen=True)
class RankedId:
    item_id: int
    rank: int  # 1-based rank within each retrieval run


def rrf_merge(
    *,
    runs: list[list[RankedId]],
    rrf_k: int = 60,
    top_k: int = 50,
) -> list[tuple[int, float]]:
    """
    Reciprocal Rank Fusion over multiple ranked runs.

    Each item receives score contribution:
        1 / (rrf_k + rank)
    """
    if top_k <= 0:
        return []
    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0")

    scores: dict[int, float] = {}
    for run in runs:
        for rid in run:
            if rid.rank <= 0:
                raise ValueError("RankedId.rank must be >= 1")
            scores[rid.item_id] = scores.get(rid.item_id, 0.0) + 1.0 / (rrf_k + rid.rank)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
