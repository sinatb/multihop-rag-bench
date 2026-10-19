from collections.abc import Collection

import numpy as np

from mhragbench.data.base import Document, Question
from mhragbench.data.loader import BaseIndex
from mhragbench.embedder.base import EmbeddedDocument, Embedder


# TODO : FAISS is created each time the code is run. It can be stored and loaded if available.
class DenseRetriever:
    def __init__(
        self,
        document_embeddings: list[EmbeddedDocument],
        documents: BaseIndex,
        embedder: Embedder,
    ):
        if not document_embeddings:
            raise ValueError("cannot build an index from no documents")
        if not documents:
            raise ValueError("The document list is not available")
        self.embedder = embedder
        self.emb_doc_ids = [doc.doc_id for doc in document_embeddings]
        if len(set(self.emb_doc_ids)) != len(self.emb_doc_ids):
            raise ValueError("duplicate doc_id in document embeddings")
        self.indexed_ids = frozenset(self.emb_doc_ids)

        self.documents = documents
        if set(self.emb_doc_ids) != set(self.documents.item_ids):
            missing = set(self.documents.item_ids) - set(self.emb_doc_ids)
            extra = set(self.emb_doc_ids) - set(self.documents.item_ids)
            raise ValueError(
                f"embeddings and documents differ: {len(missing)} documents without an "
                f"embedding, {len(extra)} embeddings without a document"
            )

        dims = {doc.embedding.shape for doc in document_embeddings}
        if len(dims) != 1 or len(next(iter(dims))) != 1:
            raise ValueError(f"embeddings must be 1-D vectors of one size, got shapes {dims}")

        import faiss

        vectors = np.ascontiguousarray(
            np.stack([doc.embedding for doc in document_embeddings]), dtype=np.float32
        )
        faiss.normalize_L2(vectors)
        self.dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vectors)

    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        import faiss

        query = self.embedder.embed_question(question).embedding
        query = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        if query.shape[1] != self.dim:
            raise ValueError(f"question embedding has size {query.shape[1]}, index has {self.dim}")
        faiss.normalize_L2(query)
        mask = set(exclude) & self.indexed_ids
        scores, rows = self.index.search(query, k + len(mask))
        results = [
            (self.emb_doc_ids[row], float(score))
            for row, score in zip(rows[0], scores[0], strict=True)
            if row != -1 and self.emb_doc_ids[row] not in mask
        ]
        return results[:k]

    def retrieve(self, question: Question, k: int, exclude: Collection[str] = ()) -> list[Document]:
        return [self.documents[doc_id] for doc_id, _ in self.search(question, k, exclude)]
