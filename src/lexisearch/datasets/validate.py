from lexisearch.datasets.models import NormalizedDocument


def validate_document(doc: NormalizedDocument) -> tuple[bool, str]:
    if not doc.doc_id.strip():
        return False, "doc_id is empty"
    if not doc.text.strip():
        return False, "text is empty"
    return True, ""


def keep_valid_documents(
    docs: list[NormalizedDocument],
    *,
    strict: bool,
) -> list[NormalizedDocument]:
    valid_docs: list[NormalizedDocument] = []
    for doc in docs:
        ok, reason = validate_document(doc)
        if ok:
            valid_docs.append(doc)
            continue
        if strict:
            raise ValueError(f"Invalid document {doc.doc_id!r}: {reason}")
    return valid_docs

