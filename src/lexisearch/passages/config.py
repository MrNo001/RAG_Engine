from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PassageBuildConfig:
    input_path: Path = Path("data/simple_wikipedia_sample.jsonl")
    output_path: Path = Path("data/passages.jsonl")
    chunk_size: int = 800
    chunk_overlap: int = 120
    max_chunks_per_doc: int = 12
    docs_limit: int | None = None
    strict_validation: bool = False

