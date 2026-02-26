from collections import Counter
from dataclasses import dataclass

from lexisearch.bm25.config import BM25Config
from lexisearch.bm25.math_utils import compute_idf
from lexisearch.bm25.tokenizer import tokenize
from lexisearch.passages.models import Passage


@dataclass(frozen=True)
class BM25DocumentStats:
    length: int
    term_freq: dict[str, int]


@dataclass(frozen=True)
class BM25CorpusStats:
    total_docs: int
    avg_doc_length: float
    doc_freq: dict[str, int]


@dataclass(frozen=True)
class BM25Index:
    config: BM25Config
    passages: list[Passage]
    doc_stats: list[BM25DocumentStats]
    corpus_stats: BM25CorpusStats

    def query(self, query_text: str, top_k: int) -> list[tuple[Passage, float]]:
        query_terms = tokenize(query_text)
        if not query_terms or top_k <= 0:
            return []

        scores: list[float] = []
        for stats in self.doc_stats:
            score = _score_document(
                query_terms=query_terms,
                document_stats=stats,
                corpus_stats=self.corpus_stats,
                config=self.config,
            )
            scores.append(score)

        ranked = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:top_k]
        return [(self.passages[i], float(scores[i])) for i in ranked]


def build_index(passages: list[Passage], config: BM25Config) -> BM25Index:
    doc_stats: list[BM25DocumentStats] = []
    doc_freq_counter: Counter[str] = Counter()
    total_length = 0

    for passage in passages:
        tokens = tokenize(passage.text)
        term_freq_counter = Counter(tokens)
        length = len(tokens)
        total_length += length

        doc_stats.append(BM25DocumentStats(length=length, term_freq=dict(term_freq_counter)))
        doc_freq_counter.update(term_freq_counter.keys())

    total_docs = len(passages)
    avg_doc_length = (total_length / total_docs) if total_docs > 0 else 0.0
    corpus_stats = BM25CorpusStats(
        total_docs=total_docs,
        avg_doc_length=avg_doc_length,
        doc_freq=dict(doc_freq_counter),
    )

    return BM25Index(
        config=config,
        passages=passages,
        doc_stats=doc_stats,
        corpus_stats=corpus_stats,
    )


def _score_document(
    *,
    query_terms: list[str],
    document_stats: BM25DocumentStats,
    corpus_stats: BM25CorpusStats,
    config: BM25Config,
) -> float:
    if document_stats.length == 0:
        return 0.0
    if corpus_stats.total_docs == 0:
        return 0.0

    avgdl = corpus_stats.avg_doc_length
    if avgdl <= 0.0:
        avgdl = 1.0

    score = 0.0
    unique_terms = set(query_terms)
    for term in unique_terms:
        tf = document_stats.term_freq.get(term, 0)
        if tf <= 0:
            continue

        df = corpus_stats.doc_freq.get(term, 0)
        if df <= 0:
            continue

        idf = compute_idf(corpus_stats.total_docs, df)
        numerator = tf * (config.k1 + 1.0)
        length_norm = config.k1 * (1.0 - config.b + config.b * (document_stats.length / avgdl))
        denominator = tf + length_norm
        score += idf * (numerator / denominator)

    return score

