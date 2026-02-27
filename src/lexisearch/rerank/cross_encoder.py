from dataclasses import dataclass

try:
    from sentence_transformers import CrossEncoder
except ImportError as exc:
    raise RuntimeError(
        "sentence-transformers is required for cross-encoder reranking. "
        "Install with: pip install sentence-transformers"
    ) from exc

from lexisearch.passages.models import Passage


@dataclass(frozen=True)
class RerankedPassage:
    passage: Passage
    score: float


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(self, query_text: str, passages: list[Passage], *, top_k: int) -> list[RerankedPassage]:
        if top_k <= 0 or not passages:
            return []
        pairs = [(query_text, p.text) for p in passages]
        scores = self.model.predict(pairs)
        ranked = [
            RerankedPassage(passage=passages[i], score=float(scores[i]))
            for i in range(len(passages))
        ]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]
