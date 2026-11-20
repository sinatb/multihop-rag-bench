from typing import Protocol

from mhragbench.data.base import Answer, Document, Question


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        user: str,
    ) -> str:
        """Complete a prompt with the LLM."""
        ...

    def count_tokens(self, text: str) -> int: ...


class Generator(Protocol):
    def generate(self, question: Question, context: list[Document]) -> Answer: ...
