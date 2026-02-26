from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetIngestionConfig:
    dataset_name: str = "pszemraj/simple_wikipedia"
    split: str = "train"
    sample_size: int = 200
    output_path: Path = Path("data/simple_wikipedia_sample.jsonl")
    strict_validation: bool = False

