import numpy as np

from mhragbench.data.schema import Document, Question
from mhragbench.embedder.base import EmbeddedDocument, EmbeddedQuestion
from mhragbench.utils.config import LLMConfig, parse_config


class SimpleEmbedder:
    def __init__(self, path: str):
        self.config: LLMConfig = parse_config(path)
        if self.config.embedder_name is None:
            raise ValueError(f"{path} has no models.embedder set")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.config.embedder_name)

    def embed_document(self, document: Document) -> EmbeddedDocument:
        vector = self.model.encode(document.text, normalize_embeddings=True, convert_to_numpy=True)
        return EmbeddedDocument(
            doc_id=document.doc_id, embedding=np.asarray(vector, dtype=np.float32)
        )

    def embed_question(self, question: Question) -> EmbeddedQuestion:
        vector = self.model.encode(
            question.question, normalize_embeddings=True, convert_to_numpy=True
        )
        return EmbeddedQuestion(qid=question.qid, embedding=np.asarray(vector, dtype=np.float32))
