from collections.abc import Collection, Sequence
from collections import defaultdict

from mhragbench.data.base import Document, Question
from mhragbench.data.loader import BaseIndex
from mhragbench.retriever.base import Retriever

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    scores = defaultdict(float)
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError(f"duplicate doc_id in ranking: {ranking}")
        for index, doc_id in enumerate(ranking):
            scores[doc_id] += 1 / (k + index + 1) 
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(
        self,
        retrievers: Sequence[Retriever],
        documents: BaseIndex[Document],
        depth: int = 100,
        rrf_k: int = RRF_K,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.retrievers = list(retrievers)
        self.documents = documents
        self.depth = depth
        self.rrf_k = rrf_k

    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        depth = max(self.depth, k)
        rankings = [
            [doc_id for doc_id, _ in retriever.search(question, depth, exclude)]
            for retriever in self.retrievers
        ]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]

    def retrieve(self, question: Question, k: int, exclude: Collection[str] = ()) -> list[Document]:
        return [self.documents[doc_id] for doc_id, _ in self.search(question, k, exclude)]
