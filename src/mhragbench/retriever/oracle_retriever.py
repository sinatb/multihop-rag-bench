from collections.abc import Collection

from mhragbench.data.base import Document, Label, Question
from mhragbench.data.loader import BaseIndex


class OracleRetriever:
    def __init__(self, documents: BaseIndex[Document], labels_index: BaseIndex[Label]) -> None:
        self.documents = documents
        self.labels_index = labels_index

    def search(
        self, question: Question, k: int | None = None, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        excluded = set(exclude)
        gold = [d for d in self.labels_index[question.qid].gold_doc_ids if d not in excluded]
        return [(doc_id, 1.0) for doc_id in (gold if k is None else gold[:k])]

    def retrieve(
        self, question: Question, k: int | None = None, exclude: Collection[str] = ()
    ) -> list[Document]:
        return [self.documents[doc_id] for doc_id, _ in self.search(question, k, exclude)]
