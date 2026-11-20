import numpy as np

from mhragbench.data.base import Document, Question
from mhragbench.embedder.base import EmbeddedDocument, EmbeddedQuestion


class SimpleEmbedder:
    def __init__(self, embedder_name: str, include_title: bool = False, batch_size: int = 64):
        if embedder_name is None:
            raise ValueError("No embedder defined")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(embedder_name)
        self.include_title = include_title
        self.batch_size = batch_size

    def document_text(self, document: Document) -> str:
        return f"{document.title}: {document.text}" if self.include_title else document.text

    def embed_documents(self, documents: list[Document]) -> list[EmbeddedDocument]:
        if not documents:
            return []
        vectors = self.model.encode(
            [self.document_text(doc) for doc in documents],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(documents) > self.batch_size,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        return [
            EmbeddedDocument(doc_id=doc.doc_id, embedding=vector)
            for doc, vector in zip(documents, vectors, strict=True)
        ]

    def embed_question(self, question: Question) -> EmbeddedQuestion:
        vector = self.model.encode(
            question.question, normalize_embeddings=True, convert_to_numpy=True
        )
        return EmbeddedQuestion(qid=question.qid, embedding=np.asarray(vector, dtype=np.float32))
