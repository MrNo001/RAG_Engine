from dataclasses import dataclass

from datasets import load_dataset

from lexisearch.datasets.models import NormalizedDocument


@dataclass(frozen=True)
class TechQAExample:
    example_id: str
    question: str
    answer: str
    document: str


def load_examples(split: str) -> list[TechQAExample]:
    ds = load_dataset("rojagtap/tech-qa", split=split)
    examples: list[TechQAExample] = []
    for i, row in enumerate(ds):
        examples.append(
            TechQAExample(
                example_id=str(row.get("id", f"{split}:{i}")),
                question=str(row.get("question", "")).strip(),
                answer=str(row.get("answer", "")).strip(),
                document=str(row.get("document", "")).strip(),
            )
        )
    return examples


def to_documents(examples: list[TechQAExample], *, split: str) -> list[NormalizedDocument]:
    docs: list[NormalizedDocument] = []
    for i, item in enumerate(examples):
        docs.append(
            NormalizedDocument(
                doc_id=f"rojagtap/tech-qa:{split}:{i}",
                title=item.example_id,
                text=item.document,
                url="https://huggingface.co/datasets/rojagtap/tech-qa",
                source="rojagtap/tech-qa",
            )
        )
    return docs
