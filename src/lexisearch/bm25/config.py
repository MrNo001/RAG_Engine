from dataclasses import dataclass


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75

