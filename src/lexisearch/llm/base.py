from dataclasses import dataclass


@dataclass(frozen=True)
class LLMResponse:
    text: str


class LLMClient:
    def generate(self, *, system: str, user: str) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError
