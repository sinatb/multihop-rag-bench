from collections.abc import Collection

from mhragbench.data.base import Document, Question
from mhragbench.data.loader import BaseIndex
from mhragbench.kg.base import Fact
from mhragbench.kg.graph import KnowledgeGraph
from mhragbench.kg.linking import EntityLinker


class GraphRetriever:
    def __init__(
        self,
        graph: KnowledgeGraph,
        documents: BaseIndex[Document],
        linker: EntityLinker | None = None,
        hops: int = 2,
        max_neighbors: int | None = 20,
        max_triples: int | None = 60,
    ) -> None:
        self.graph = graph
        self.documents = documents
        self.linker = linker if linker is not None else EntityLinker(graph)
        self.hops = hops
        self.max_neighbors = max_neighbors
        self.max_triples = max_triples

    def seeds(self, question: Question) -> list[str]:
        return self.linker.link(question.question)

    def facts(self, question: Question, exclude: Collection[str] = ()) -> list[Fact]:
        return self.graph.bfs(
            self.seeds(question),
            hops=self.hops,
            max_neighbors=self.max_neighbors,
            max_triples=self.max_triples,
            exclude=exclude,
        )

    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for fact in self.facts(question, exclude):
            doc_id = fact.triple.source_doc_id
            if doc_id in self.documents and doc_id not in scores:
                scores[doc_id] = 1 / (1 + fact.hop_n)
        return list(scores.items())[:k]

    def retrieve(self, question: Question, k: int, exclude: Collection[str] = ()) -> list[Document]:
        return [self.documents[doc_id] for doc_id, _ in self.search(question, k, exclude)]
