import os
from pathlib import Path

from lexisearch.datasets.config import DatasetIngestionConfig
from lexisearch.datasets.pipeline import build_dataset_artifact


def main() -> None:
    config = DatasetIngestionConfig(
        dataset_name=os.getenv("HF_DATASET", "pszemraj/simple_wikipedia"),
        split=os.getenv("HF_SPLIT", "train"),
        sample_size=int(os.getenv("HF_SAMPLE_N", "1000")),
        output_path=Path(os.getenv("HF_OUT_PATH", "data/simple_wikipedia_sample.jsonl")),
        strict_validation=os.getenv("STRICT_VALIDATION", "").lower() in {"1", "true", "yes"},
    )
    docs = build_dataset_artifact(config)
    print(f"Wrote {len(docs)} documents to {config.output_path}")


if __name__ == "__main__":
    main()

