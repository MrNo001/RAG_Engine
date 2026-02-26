from lexisearch.passages.models import Passage


def validate_passage(passage: Passage) -> tuple[bool, str]:
    if passage.passage_id <= 0:
        return False, "passage_id must be positive"
    if not passage.doc_id.strip():
        return False, "doc_id is empty"
    if not passage.text.strip():
        return False, "text is empty"
    return True, ""


def keep_valid_passages(passages: list[Passage], *, strict: bool) -> list[Passage]:
    valid_passages: list[Passage] = []
    for passage in passages:
        ok, reason = validate_passage(passage)
        if ok:
            valid_passages.append(passage)
            continue
        if strict:
            raise ValueError(f"Invalid passage {passage.passage_id}: {reason}")
    return valid_passages

