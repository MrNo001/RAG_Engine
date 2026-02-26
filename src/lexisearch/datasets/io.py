import json
from pathlib import Path

from lexisearch.datasets.models import NormalizedDocument


def write_jsonl(documents: list[NormalizedDocument], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(
                json.dumps(
                    {
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "text": doc.text,
                        "url": doc.url,
                        "source": doc.source,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

