from typing import Protocol

import numpy as np
from pydantic import BaseModel

from mhragbench.data.schema import Document


class EmbeddedDocument(BaseModel):
    doc_id: str
    embedding: np.ndarray


class Embedder(Protocol):
    def embed(self, document: Document) -> EmbeddedDocument: ...
