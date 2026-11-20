from collections.abc import Collection
from typing import Protocol

from mhragbench.data.base import Document, Question


class Retriever(Protocol):
    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]: ...

    def retrieve(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[Document]: ...
