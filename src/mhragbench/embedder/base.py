from typing import Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict

from mhragbench.data.base import Document, Question


class EmbeddedDocument(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    doc_id: str
    embedding: np.ndarray


class EmbeddedQuestion(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    qid: str
    embedding: np.ndarray


# TODO : Enable batch document processing.
class Embedder(Protocol):
    def embed_document(self, document: Document) -> EmbeddedDocument: ...
    def embed_question(self, question: Question) -> EmbeddedQuestion: ...
