import math


def compute_idf(total_docs: int, doc_freq: int) -> float:
    """
    BM25 idf variant:
    idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
    """
    numerator = max(0.0, float(total_docs - doc_freq) + 0.5)
    denominator = float(doc_freq) + 0.5
    return math.log1p(numerator / denominator)

