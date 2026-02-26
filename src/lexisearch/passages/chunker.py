def chunk_text(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping character chunks."""
    clean_text = (text or "").strip()
    if not clean_text:
        return []

    if chunk_size <= 0:
        return [clean_text]

    safe_overlap = max(0, overlap)
    if safe_overlap >= chunk_size:
        safe_overlap = chunk_size // 4

    chunks: list[str] = []
    start = 0
    total = len(clean_text)

    while start < total:
        end = min(total, start + chunk_size)
        chunk = clean_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= total:
            break
        start = max(0, end - safe_overlap)

    return chunks

