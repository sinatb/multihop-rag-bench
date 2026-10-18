from typing import Protocol

from mhragbench.data.schema import Answer, Document, Question


class LLMClient(Protocol):
    """
    Any LLM client (based on the run config) needs to implement this
    """

    def complete(
        self,
        system: str,
        user: str,
    ) -> str:
        """Complete a prompt with the LLM."""
        ...


class Generator(Protocol):
    """
    Any generator (based on run config) needs to implement this
    """

    def generate(self, question: Question, context: list[Document]) -> Answer: ...
