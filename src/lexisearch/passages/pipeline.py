from lexisearch.passages.builder import build_passages
from lexisearch.passages.config import PassageBuildConfig
from lexisearch.passages.io import read_documents_jsonl, write_passages_jsonl
from lexisearch.passages.models import Passage
from lexisearch.passages.validate import keep_valid_passages


def build_passage_artifact(config: PassageBuildConfig) -> list[Passage]:
    documents = read_documents_jsonl(config.input_path, limit=config.docs_limit)
    passages = build_passages(
        documents,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        max_chunks_per_doc=config.max_chunks_per_doc,
    )
    valid_passages = keep_valid_passages(passages, strict=config.strict_validation)
    write_passages_jsonl(valid_passages, config.output_path)
    return valid_passages

