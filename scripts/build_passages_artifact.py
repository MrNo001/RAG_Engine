import os
from pathlib import Path

from lexisearch.passages.config import PassageBuildConfig
from lexisearch.passages.pipeline import build_passage_artifact


def main() -> None:
    raw_docs_limit = os.getenv("DOCS_N")
    docs_limit = int(raw_docs_limit) if raw_docs_limit else None

    config = PassageBuildConfig(
        input_path=Path(os.getenv("DOCS_JSONL_PATH", "data/simple_wikipedia_sample.jsonl")),
        output_path=Path(os.getenv("PASSAGES_JSONL_PATH", "data/passages.jsonl")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        max_chunks_per_doc=int(os.getenv("MAX_CHUNKS_PER_DOC", "12")),
        docs_limit=docs_limit,
        strict_validation=os.getenv("STRICT_VALIDATION", "").lower() in {"1", "true", "yes"},
    )
    passages = build_passage_artifact(config)
    print(f"Wrote {len(passages)} passages to {config.output_path}")


if __name__ == "__main__":
    main()

