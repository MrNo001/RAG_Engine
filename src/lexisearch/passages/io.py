import json
from pathlib import Path

from lexisearch.datasets.models import NormalizedDocument
from lexisearch.passages.models import Passage


def read_documents_jsonl(path: Path, *, limit: int | None = None) -> list[NormalizedDocument]:
    documents: list[NormalizedDocument] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            row = json.loads(line)
            documents.append(
                NormalizedDocument(
                    doc_id=row.get("doc_id", ""),
                    title=row.get("title", ""),
                    text=row.get("text", ""),
                    url=row.get("url", ""),
                    source=row.get("source", ""),
                )
            )
    return documents


def read_passages_jsonl(path: Path, *, limit: int | None = None) -> list[Passage]:
    passages: list[Passage] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            row = json.loads(line)
            passages.append(
                Passage(
                    passage_id=int(row["passage_id"]),
                    doc_id=row.get("doc_id", ""),
                    title=row.get("title", ""),
                    url=row.get("url", ""),
                    source=row.get("source", ""),
                    chunk_index=int(row.get("chunk_index", 0)),
                    text=row.get("text", ""),
                )
            )
    return passages


def write_passages_jsonl(passages: list[Passage], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for passage in passages:
            f.write(
                json.dumps(
                    {
                        "passage_id": passage.passage_id,
                        "doc_id": passage.doc_id,
                        "title": passage.title,
                        "url": passage.url,
                        "source": passage.source,
                        "chunk_index": passage.chunk_index,
                        "text": passage.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

