from datasets import Dataset, load_dataset

from lexisearch.datasets.models import DatasetRow


def fetch_dataset_split(dataset_name: str, split: str) -> Dataset:
    """Load a dataset split from Hugging Face."""
    return load_dataset(dataset_name, split=split)


def sample_rows(dataset: Dataset, sample_size: int) -> list[DatasetRow]:
    """Take a deterministic first-N sample from a dataset."""
    if sample_size <= 0:
        return []
    selected = dataset.select(range(min(sample_size, len(dataset))))
    return [DatasetRow(data=dict(row)) for row in selected]

