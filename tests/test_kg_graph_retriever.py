"""Tests for `GraphRetriever` (mhragbench/retriever/graph_retriever.py): the graph as a retriever.

These tests are written before the code (TDD). They pin down this API:

    class GraphRetriever:
        def __init__(self, graph: KnowledgeGraph, documents: BaseIndex[Document],
                     linker: EntityLinker | None = None,   # None -> EntityLinker(graph)
                     hops: int = 2, max_neighbors: int | None = 20,
                     max_triples: int | None = 60) -> None
        def seeds(self, question: Question) -> list[str]
        def facts(self, question: Question, exclude: Collection[str] = ()) -> list[Fact]
        def search(self, question, k, exclude=()) -> list[tuple[str, float]]
        def retrieve(self, question, k, exclude=()) -> list[Document]

It implements the `Retriever` protocol (retriever/base.py), so `HybridRetriever` can fuse it
with dense and BM25 through RRF without any change.

Rules:
- `seeds` links `question.question` with the linker.
- `facts` is `graph.bfs(seeds, hops, max_neighbors, max_triples, exclude)`, in BFS order.
- `search` turns facts into passages (provenance): each fact's `source_doc_id`, in order of
  first appearance, without duplicates, cut to `k`. The score is `1 / (1 + hop_n)` of the
  first fact from that passage (hop 1 -> 0.5, hop 2 -> 1/3), so scores never increase.
- A source id that is not in `documents` is skipped, so `retrieve` cannot raise KeyError.
- `exclude` is passed to the BFS: a masked passage never appears, and its triples are not
  followed.
- A question with no linked entity gives an empty ranking. RRF then simply gets nothing from
  the graph.
- `retrieve` returns the `Document`s of `search`, in the same order.
"""

from collections.abc import Collection
from pathlib import Path

import pytest

from mhragbench.data.base import Document, Label, Question
from mhragbench.data.loader import BaseIndex, load_jsonl
from mhragbench.kg.base import Fact, Triple
from mhragbench.kg.graph import KnowledgeGraph
from mhragbench.kg.linking import EntityLinker
from mhragbench.retriever.fusion import HybridRetriever
from mhragbench.retriever.graph_retriever import GraphRetriever

PACK = Path(__file__).resolve().parents[1] / "data" / "course_pack_v1"

Q0002 = (
    "Which film has the director who was born later, "
    "The Third Side Of The River or Escape From L.A.?"
)


def t(subject: str, relation: str, obj: str, doc: str) -> Triple:
    return Triple(subject=subject, relation=relation, object=obj, source_doc_id=doc)


# The q0002 chain plus another Carpenter film, a triple whose passage is not in the corpus,
# and an unrelated passage (p00001) that only the fake dense retriever finds.
T1 = t("Escape from L.A.", "director", "John Carpenter", "p01066")
T2 = t("Escape from L.A.", "publication date", "1996", "p01066")
T3 = t("John Carpenter", "date of birth", "January 16, 1948", "p01750")
T4 = t("The Third Side of the River", "director", "Celina Murga", "p03489")
T5 = t("Celina Murga", "date of birth", "April 6, 1973", "p00620")
T6 = t("Halloween (1978 film)", "director", "John Carpenter", "p00500")
T7 = t("Celina Murga", "spouse", "Somebody", "p99999")  # p99999 is not in the corpus
TRIPLES = [T1, T2, T3, T4, T5, T6, T7]
DOC_IDS = ["p00001", "p01066", "p01750", "p03489", "p00620", "p00500"]

# BFS order for Q0002 with 2 hops: the films' passages at hop 1, the directors' at hop 2
Q0002_DOCS = ["p03489", "p01066", "p00620", "p01750", "p00500"]


def question(text: str = Q0002, qid: str = "q0002") -> Question:
    return Question(qid=qid, question=text, type="bridge_comparison")


def ids(results: list[tuple[str, float]]) -> list[str]:
    return [doc_id for doc_id, _ in results]


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def graph() -> KnowledgeGraph:
    return KnowledgeGraph(TRIPLES)


@pytest.fixture
def documents() -> BaseIndex[Document]:
    return BaseIndex(
        [
            Document(doc_id=d, title=d, text=f"text of {d}", sentences=[f"text of {d}"])
            for d in DOC_IDS
        ]
    )


@pytest.fixture
def retriever(graph: KnowledgeGraph, documents: BaseIndex[Document]) -> GraphRetriever:
    return GraphRetriever(graph, documents)


class FakeRanked:
    """A fixed ranking that honours k and exclude, standing in for dense retrieval."""

    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking

    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        kept = [d for d in self.ranking if d not in set(exclude)]
        return [(d, 1.0 / (i + 1)) for i, d in enumerate(kept)][:k]

    def retrieve(self, question, k, exclude=()):
        raise AssertionError("HybridRetriever should call search, not retrieve")


# --------------------------------------------------------------------------- seeds / facts


def test_seeds_come_from_the_linker(retriever: GraphRetriever) -> None:
    assert retriever.seeds(question()) == ["the third side of the river", "escape from l a"]


def test_default_linker_is_built_from_the_graph(retriever: GraphRetriever) -> None:
    assert isinstance(retriever.linker, EntityLinker)


def test_a_given_linker_is_used(graph: KnowledgeGraph, documents: BaseIndex[Document]) -> None:
    class OnlyCarpenter:
        def link(self, text: str) -> list[str]:
            return ["john carpenter"]

    custom = GraphRetriever(graph, documents, linker=OnlyCarpenter(), hops=1)
    assert custom.seeds(question()) == ["john carpenter"]
    assert [f.triple for f in custom.facts(question())] == [T1, T3, T6]


def test_facts_are_the_bfs_from_the_seeds(graph: KnowledgeGraph, retriever: GraphRetriever) -> None:
    seeds = retriever.seeds(question())
    expected = graph.bfs(seeds, hops=2, max_neighbors=20, max_triples=60)
    assert retriever.facts(question()) == expected
    assert [f.hop_n for f in expected] == [1, 1, 1, 2, 2, 2, 2]


def test_hops_setting_is_used(graph: KnowledgeGraph, documents: BaseIndex[Document]) -> None:
    one_hop = GraphRetriever(graph, documents, hops=1)
    assert [f.triple for f in one_hop.facts(question())] == [T4, T1, T2]


def test_max_triples_setting_is_used(graph: KnowledgeGraph, documents: BaseIndex[Document]) -> None:
    capped = GraphRetriever(graph, documents, max_triples=2)
    assert [f.triple for f in capped.facts(question())] == [T4, T1]


def test_max_neighbors_setting_is_used(
    graph: KnowledgeGraph, documents: BaseIndex[Document]
) -> None:
    capped = GraphRetriever(graph, documents, max_neighbors=1)
    # one fact per expanded node: River, Escape, then Murga and Carpenter at hop 2
    assert [f.triple for f in capped.facts(question())] == [T4, T1, T5, T3]


def test_facts_honour_exclude(retriever: GraphRetriever) -> None:
    triples = [f.triple for f in retriever.facts(question(), exclude={"p01750"})]
    assert T3 not in triples
    assert T6 in triples


# --------------------------------------------------------------------------- search / retrieve


def test_search_ranks_source_passages_by_first_appearance(retriever: GraphRetriever) -> None:
    # p01066 backs two facts but appears once; p99999 is not in the corpus
    assert ids(retriever.search(question(), k=10)) == Q0002_DOCS


def test_search_scores_by_hop_of_first_fact(retriever: GraphRetriever) -> None:
    scores = dict(retriever.search(question(), k=10))
    assert scores["p03489"] == pytest.approx(1 / 2)
    assert scores["p01066"] == pytest.approx(1 / 2)
    assert scores["p01750"] == pytest.approx(1 / 3)
    values = list(scores.values())
    assert values == sorted(values, reverse=True)


def test_search_cuts_to_k(retriever: GraphRetriever) -> None:
    assert ids(retriever.search(question(), k=2)) == Q0002_DOCS[:2]


def test_search_skips_sources_outside_the_corpus(retriever: GraphRetriever) -> None:
    assert "p99999" not in ids(retriever.search(question(), k=10))
    retriever.retrieve(question(), k=10)  # must not raise KeyError


def test_masked_passage_never_appears(retriever: GraphRetriever) -> None:
    found = ids(retriever.search(question(), k=10, exclude={"p01750"}))
    assert found == ["p03489", "p01066", "p00620", "p00500"]


def test_masking_a_film_hides_its_whole_chain(retriever: GraphRetriever) -> None:
    # every Escape from L.A. triple comes from p01066, so Carpenter is never reached
    found = ids(retriever.search(question(), k=10, exclude=["p01066"]))
    assert found == ["p03489", "p00620"]


def test_no_linked_entity_gives_an_empty_ranking(retriever: GraphRetriever) -> None:
    assert retriever.search(question("Who was born later?"), k=10) == []
    assert retriever.retrieve(question("Who was born later?"), k=10) == []


def test_retrieve_returns_documents_in_search_order(
    retriever: GraphRetriever, documents: BaseIndex[Document]
) -> None:
    docs = retriever.retrieve(question(), k=3)
    assert docs == [documents[d] for d in Q0002_DOCS[:3]]


def test_search_is_deterministic(retriever: GraphRetriever) -> None:
    assert retriever.search(question(), k=10) == retriever.search(question(), k=10)


def test_facts_returns_fact_objects(retriever: GraphRetriever) -> None:
    assert all(isinstance(f, Fact) for f in retriever.facts(question()))


# --------------------------------------------------------------------------- fusion


def test_fusion_brings_in_the_bridge_passages(
    retriever: GraphRetriever, documents: BaseIndex[Document]
) -> None:
    # dense finds the films and an unrelated passage, never the directors' passages
    dense = FakeRanked(["p00001", "p01066", "p03489"])
    hybrid = HybridRetriever([dense, retriever], documents)
    top = ids(hybrid.search(question(), k=5))
    assert {"p00620", "p01750"} <= set(top)
    # the films, found by both, rank above everything found by one retriever only
    assert set(top[:2]) == {"p01066", "p03489"}


def test_fusion_forwards_exclude_to_the_graph(
    retriever: GraphRetriever, documents: BaseIndex[Document]
) -> None:
    hybrid = HybridRetriever([FakeRanked(["p00001"]), retriever], documents)
    assert "p01750" not in ids(hybrid.search(question(), k=10, exclude={"p01750"}))


# --------------------------------------------------------------------------- course pack


@pytest.fixture(scope="module")
def silver_retriever() -> GraphRetriever:
    if not (PACK / "silver_kg.jsonl").exists():
        pytest.skip("silver KG not downloaded")
    graph = KnowledgeGraph.from_jsonl(str(PACK / "silver_kg.jsonl"))
    documents = BaseIndex(load_jsonl(str(PACK / "corpus.jsonl"), Document))
    return GraphRetriever(graph, documents)


@pytest.mark.pack
def test_silver_q0002_top10_has_every_gold_passage(silver_retriever: GraphRetriever) -> None:
    top = ids(silver_retriever.search(question(), k=10))
    assert {"p03489", "p01066", "p00620", "p01750"} <= set(top)


@pytest.mark.pack
def test_silver_two_hops_cover_most_bridge_comparisons(silver_retriever: GraphRetriever) -> None:
    questions = load_jsonl(str(PACK / "questions_dev.jsonl"), Question)
    labels = BaseIndex(load_jsonl(str(PACK / "labels_dev.jsonl"), Label))
    bridge = [q for q in questions if q.type == "bridge_comparison"]
    hit_all = sum(
        set(labels[q.qid].gold_doc_ids) <= set(ids(silver_retriever.search(q, k=10)))
        for q in bridge
    )
    # 62 of 66 when written; phase 1 dense retrieval rarely gets all four
    assert hit_all / len(bridge) >= 0.85
