from typing import Protocol

from pydantic import BaseModel

from mhragbench.data.schema import Document, Question


class Generation(BaseModel):
    response: str
    answer: str  # this is the parsed answer from the response
    prompt: str


class RetrievalConfig(BaseModel):
    unit: str
    k: int


class LLMConfig(BaseModel):
    model_name: str
    split: str
    model_temp: float
    embedder_name: str | None
    reranker_name: str | None
    retrieval_conf: RetrievalConfig | None
    max_context_tokens: int
    prompt_file: str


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

    def generate(self, question: Question, context: list[Document]) -> Generation: ...
