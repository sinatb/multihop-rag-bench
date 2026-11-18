"""Tests for Reciprocal Rank Fusion and the HybridRetriever. No models or faiss needed."""

from collections.abc import Collection

import pytest

from mhragbench.data.base import Document, Question
from mhragbench.data.loader import BaseIndex
from mhragbench.retriever.fusion import RRF_K, HybridRetriever, reciprocal_rank_fusion


def doc(doc_id: str) -> Document:
    return Document(doc_id=doc_id, title=doc_id, text=doc_id, sentences=[])


def docs(*doc_ids: str) -> BaseIndex[Document]:
    return BaseIndex([doc(doc_id) for doc_id in doc_ids])


def question(qid: str = "q") -> Question:
    return Question(qid=qid, question="who?", type="t")


def ids(results: list[tuple[str, float]]) -> list[str]:
    return [doc_id for doc_id, _ in results]


# --------------------------------------------------------------------------- reciprocal_rank_fusion


def test_default_k_is_60():
    assert RRF_K == 60


def test_two_lists_by_hand():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]]))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_result_is_sorted_by_score():
    assert ids(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]])) == ["a", "c", "b"]


def test_rank_starts_at_one():
    assert reciprocal_rank_fusion([["a"]]) == [("a", pytest.approx(1 / 61))]


def test_document_in_one_list_only_gets_one_contribution():
    fused = dict(reciprocal_rank_fusion([["a", "x"], ["a"]]))
    assert fused["x"] == pytest.approx(1 / 62)
    assert set(fused) == {"a", "x"}


def test_agreement_beats_a_single_top_rank():
    # b is 2nd in both lists. a and c are each 1st in one list and missing from the other.
    assert ids(reciprocal_rank_fusion([["a", "b"], ["c", "b"]]))[0] == "b"


def test_custom_k():
    fused = dict(reciprocal_rank_fusion([["a", "b"]], k=0))
    assert fused == {"a": pytest.approx(1.0), "b": pytest.approx(0.5)}


def test_ties_are_broken_by_doc_id():
    assert ids(reciprocal_rank_fusion([["b", "a"], ["a", "b"]])) == ["a", "b"]
    assert ids(reciprocal_rank_fusion([["z"], ["y"]])) == ["y", "z"]


def test_order_of_rankings_does_not_matter():
    lists = [["a", "b", "c"], ["c", "d"], ["d", "a"]]
    assert reciprocal_rank_fusion(lists) == reciprocal_rank_fusion(lists[::-1])


@pytest.mark.parametrize("rankings", [[], [[]], [[], []]])
def test_no_candidates_gives_empty_result(rankings):
    assert reciprocal_rank_fusion(rankings) == []


def test_duplicate_inside_one_ranking_raises():
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion([["a", "b", "a"]])


def test_same_id_in_different_rankings_is_fine():
    assert ids(reciprocal_rank_fusion([["a"], ["a"]])) == ["a"]


# --------------------------------------------------------------------------- HybridRetriever


class FakeRanked:
    """Returns a fixed ranking, honours k and exclude, and records how it was called."""

    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking
        self.calls: list[tuple[int, frozenset[str]]] = []

    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        self.calls.append((k, frozenset(exclude)))
        kept = [d for d in self.ranking if d not in set(exclude)]
        return [(d, 1.0 / (i + 1)) for i, d in enumerate(kept)][:k]

    def retrieve(self, question, k, exclude=()):
        raise AssertionError("HybridRetriever should call search, not retrieve")


CORPUS = docs("a", "b", "c", "d")


def test_hybrid_fuses_both_rankings():
    hybrid = HybridRetriever([FakeRanked(["a", "b", "c"]), FakeRanked(["c", "a"])], CORPUS)
    assert ids(hybrid.search(question(), 3)) == ["a", "c", "b"]


def test_hybrid_respects_k():
    hybrid = HybridRetriever([FakeRanked(["a", "b", "c"]), FakeRanked(["c", "a"])], CORPUS)
    assert ids(hybrid.search(question(), 1)) == ["a"]


def test_hybrid_forwards_exclude_so_masked_docs_take_no_rank():
    dense, sparse = FakeRanked(["a", "b"]), FakeRanked(["a", "c"])
    hybrid = HybridRetriever([dense, sparse], CORPUS)
    fused = dict(hybrid.search(question(), 5, exclude={"a"}))
    assert "a" not in fused
    assert fused["b"] == pytest.approx(1 / 61)  # b moved up to rank 1 once a was masked
    assert dense.calls[0][1] == sparse.calls[0][1] == frozenset({"a"})


def test_hybrid_asks_each_retriever_for_depth_candidates():
    dense, sparse = FakeRanked(["a"]), FakeRanked(["b"])
    HybridRetriever([dense, sparse], CORPUS, depth=50).search(question(), 10)
    assert dense.calls[0][0] == sparse.calls[0][0] == 50


def test_hybrid_depth_is_at_least_k():
    dense = FakeRanked(["a"])
    HybridRetriever([dense], CORPUS, depth=5).search(question(), 20)
    assert dense.calls[0][0] == 20


def test_hybrid_uses_its_rrf_k():
    hybrid = HybridRetriever([FakeRanked(["a"])], CORPUS, rrf_k=10)
    assert hybrid.search(question(), 1) == [("a", pytest.approx(1 / 11))]


def test_hybrid_retrieve_returns_documents():
    hybrid = HybridRetriever([FakeRanked(["b", "a"]), FakeRanked(["b"])], CORPUS)
    results = hybrid.retrieve(question(), 2)
    assert all(isinstance(d, Document) for d in results)
    assert [d.doc_id for d in results] == ["b", "a"]


def test_hybrid_with_one_empty_retriever_uses_the_other():
    hybrid = HybridRetriever([FakeRanked([]), FakeRanked(["d", "c"])], CORPUS)
    assert ids(hybrid.search(question(), 5)) == ["d", "c"]


def test_hybrid_rejects_no_retrievers():
    with pytest.raises(ValueError, match="at least one"):
        HybridRetriever([], CORPUS)


def test_hybrid_rejects_bad_depth():
    with pytest.raises(ValueError, match="depth"):
        HybridRetriever([FakeRanked(["a"])], CORPUS, depth=0)


@pytest.mark.parametrize("module", ["dense_retriever", "bm25_retriever"])
def test_concrete_retrievers_expose_search(module):
    import importlib

    cls_name = {"dense_retriever": "DenseRetriever", "bm25_retriever": "BM25Retriever"}[module]
    cls = getattr(importlib.import_module(f"mhragbench.retriever.{module}"), cls_name)
    assert callable(getattr(cls, "search", None)) and callable(getattr(cls, "retrieve", None))
