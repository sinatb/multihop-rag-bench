from collections import defaultdict
from collections.abc import Collection

from mhragbench.data.base import Document, Question
from mhragbench.data.loader import BaseIndex
from mhragbench.retriever.base import Retriever

UNIT_SEPARATOR = "#"


def sentence_index(documents: BaseIndex[Document]) -> BaseIndex[Document]:
    return BaseIndex(
        [
            Document(
                doc_id=f"{doc.doc_id}{UNIT_SEPARATOR}{i}",
                title=doc.title,
                text=sentence,
                sentences=[sentence],
            )
            for doc in documents
            for i, sentence in enumerate(doc.sentences)
        ]
    )


def parent_id(unit_id: str) -> str:
    return unit_id.rsplit(UNIT_SEPARATOR, 1)[0]


class MaxPoolRetriever:
    def __init__(
        self,
        inner: Retriever,
        documents: BaseIndex[Document],
        units: BaseIndex[Document],
        depth: int = 200,
    ) -> None:
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.inner = inner
        self.documents = documents
        self.depth = depth
        self.units_of: dict[str, list[str]] = defaultdict(list)
        for unit_id in units.item_ids:
            self.units_of[parent_id(unit_id)].append(unit_id)

    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        # excluding a passage must exclude every one of its sentences
        excluded_units = [unit for doc_id in exclude for unit in self.units_of.get(doc_id, [])]
        best: dict[str, float] = {}
        for unit_id, score in self.inner.search(question, max(self.depth, k), excluded_units):
            best.setdefault(parent_id(unit_id), score)
            if len(best) == k:
                break
        return list(best.items())

    def retrieve(self, question: Question, k: int, exclude: Collection[str] = ()) -> list[Document]:
        return [self.documents[doc_id] for doc_id, _ in self.search(question, k, exclude)]
