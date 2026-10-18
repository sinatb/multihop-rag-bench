from typing import Protocol

from mhragbench.data.schema import Document, Question


class Retriever(Protocol):
    def retrieve(self, question: Question, k: int) -> list[Document]: ...
