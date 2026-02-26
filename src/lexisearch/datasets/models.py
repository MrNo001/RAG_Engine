from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NormalizedDocument:
    """Canonical document shape used by downstream retrieval modules."""

    doc_id: str
    title: str
    text: str
    url: str
    source: str


@dataclass(frozen=True)
class DatasetRow:
    """Wrapper around provider rows to keep normalization interfaces typed."""

    data: dict[str, Any]

