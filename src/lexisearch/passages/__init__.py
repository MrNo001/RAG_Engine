"""Passage chunking package for LexiSearch."""

from lexisearch.passages.config import PassageBuildConfig
from lexisearch.passages.models import Passage
from lexisearch.passages.pipeline import build_passage_artifact

__all__ = [
    "PassageBuildConfig",
    "Passage",
    "build_passage_artifact",
]

