from dataclasses import dataclass

from lexisearch.llm.base import LLMClient
from lexisearch.passages.models import Passage


@dataclass(frozen=True)
class Citation:
    cite_id: str
    title: str
    url: str
    passage_id: int


def build_context(passages: list[Passage]) -> tuple[str, list[Citation]]:
    citations: list[Citation] = []
    blocks: list[str] = []
    for idx, passage in enumerate(passages, start=1):
        cite_id = f"S{idx}"
        citations.append(
            Citation(
                cite_id=cite_id,
                title=passage.title,
                url=passage.url,
                passage_id=passage.passage_id,
            )
        )
        blocks.append(
            f"[{cite_id}] title={passage.title!r} url={passage.url!r} "
            f"doc_id={passage.doc_id!r} passage_id={passage.passage_id} chunk={passage.chunk_index}\n"
            f"{passage.text}"
        )
    return "\n\n".join(blocks), citations


def answer_question(*, llm: LLMClient, question: str, passages: list[Passage]) -> str:
    context, _ = build_context(passages)
    system_prompt = (
        "You are a helpful assistant. Answer using only the provided sources. "
        "If sources are insufficient, say you don't know. Include citations like [S1], [S2] inline."
    )
    user_prompt = f"Question:\n{question}\n\nSources:\n{context}\n\nAnswer:"
    return llm.generate(system=system_prompt, user=user_prompt).text


def answer_question_without_rag(*, llm: LLMClient, question: str) -> str:
    system_prompt = (
        "You are a helpful assistant. Answer the question directly using your model knowledge only. "
        "Do not cite external sources."
    )
    user_prompt = f"Question:\n{question}\n\nAnswer:"
    return llm.generate(system=system_prompt, user=user_prompt).text
