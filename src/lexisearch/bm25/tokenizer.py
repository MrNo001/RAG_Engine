import re


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used by BM25."""
    return _TOKEN_RE.findall((text or "").lower())

