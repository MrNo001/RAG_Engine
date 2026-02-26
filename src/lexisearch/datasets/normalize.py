from lexisearch.datasets.models import DatasetRow, NormalizedDocument


def _pick_first_non_empty(row: dict, keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _best_effort_text(row: dict) -> str:
    string_values = [v.strip() for v in row.values() if isinstance(v, str) and v.strip()]
    if not string_values:
        return ""
    return max(string_values, key=len)


def normalize_row(row: DatasetRow, *, dataset_name: str, split: str, index: int) -> NormalizedDocument:
    raw = row.data
    title = _pick_first_non_empty(raw, ["title", "page_title", "name"])
    text = _pick_first_non_empty(raw, ["text", "content", "article"])
    url = _pick_first_non_empty(raw, ["url", "source_url", "source"])

    if not text:
        text = _best_effort_text(raw)

    doc_id = f"{dataset_name}:{split}:{index}"
    return NormalizedDocument(
        doc_id=doc_id,
        title=title,
        text=text,
        url=url,
        source=dataset_name,
    )


def normalize_rows(rows: list[DatasetRow], *, dataset_name: str, split: str) -> list[NormalizedDocument]:
    docs: list[NormalizedDocument] = []
    for i, row in enumerate(rows):
        docs.append(normalize_row(row, dataset_name=dataset_name, split=split, index=i))
    return docs

