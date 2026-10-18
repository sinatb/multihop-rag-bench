import numpy as np

from mhragbench.data.schema import Document, Question
from mhragbench.embedder.base import EmbeddedDocument


class DenseRetriever:
    def __init__(self, documents: list[EmbeddedDocument]):
        if not documents:
            raise ValueError("cannot build an index from no documents")
        self.doc_ids = [doc.doc_id for doc in documents]
        if len(set(self.doc_ids)) != len(self.doc_ids):
            raise ValueError("duplicate doc_id in documents")
        dims = {doc.embedding.shape for doc in documents}
        if len(dims) != 1 or len(next(iter(dims))) != 1:
            raise ValueError(f"embeddings must be 1-D vectors of one size, got shapes {dims}")

        import faiss

        vectors = np.ascontiguousarray(
            np.stack([doc.embedding for doc in documents]), dtype=np.float32
        )
        faiss.normalize_L2(vectors)
        self.dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vectors)

    def retrieve(self, question: Question, k: int) -> list[Document]: ...
