from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    passage_id: int
    doc_id: str
    title: str
    url: str
    source: str
    chunk_index: int
    text: str

