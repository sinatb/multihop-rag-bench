from typing import Protocol

import numpy as np

from mhragbench.data.schema import Document, Question


class Retriever(Protocol):
    def retrieve(self, question: Question, k: int) -> list[Document]: ...


class Embedder(Protocol):
    def embed(self, text: str) -> np.ndarray:
        """Return a 1-D float32 vector for the text (the dtype FAISS expects)."""
        ...
