from lexisearch.datasets.models import NormalizedDocument
from lexisearch.passages.chunker import chunk_text
from lexisearch.passages.models import Passage


def build_passages(
    documents: list[NormalizedDocument],
    *,
    chunk_size: int,
    chunk_overlap: int,
    max_chunks_per_doc: int,
) -> list[Passage]:
    passages: list[Passage] = []
    next_id = 1

    for doc in documents:
        chunks = chunk_text(doc.text, chunk_size=chunk_size, overlap=chunk_overlap)
        if max_chunks_per_doc > 0:
            chunks = chunks[:max_chunks_per_doc]

        for index, chunk in enumerate(chunks):
            passages.append(
                Passage(
                    passage_id=next_id,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    url=doc.url,
                    source=doc.source,
                    chunk_index=index,
                    text=chunk,
                )
            )
            next_id += 1

    return passages

