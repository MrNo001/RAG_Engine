from lexisearch.datasets.config import DatasetIngestionConfig
from lexisearch.datasets.fetch import fetch_dataset_split, sample_rows
from lexisearch.datasets.io import write_jsonl
from lexisearch.datasets.models import NormalizedDocument
from lexisearch.datasets.normalize import normalize_rows
from lexisearch.datasets.validate import keep_valid_documents


def build_dataset_artifact(config: DatasetIngestionConfig) -> list[NormalizedDocument]:
    dataset = fetch_dataset_split(config.dataset_name, config.split)
    rows = sample_rows(dataset, config.sample_size)
    docs = normalize_rows(rows, dataset_name=config.dataset_name, split=config.split)
    valid_docs = keep_valid_documents(docs, strict=config.strict_validation)
    write_jsonl(valid_docs, config.output_path)
    return valid_docs

