"""Tests for sentence units and max-pooling them back to passages."""

from collections.abc import Collection

import pytest

from mhragbench.data.base import Document, Question
from mhragbench.data.loader import BaseIndex
from mhragbench.retriever.bm25_retriever import BM25Retriever
from mhragbench.retriever.fusion import HybridRetriever
from mhragbench.retriever.sentence_pool import MaxPoolRetriever, parent_id, sentence_index

QUESTION = Question(qid="q1", question="when was the director born?", type="compositional")
DOCUMENTS = BaseIndex(
    [
        Document(
            doc_id="p1",
            title="Anna Berg",
            text="Anna Berg is a Swedish film director. She was born in 1961.",
            sentences=["Anna Berg is a Swedish film director.", "She was born in 1961."],
        ),
        Document(
            doc_id="p2",
            title="The Quiet Harbour",
            text="The Quiet Harbour is a drama film. It was directed by Anna Berg.",
            sentences=["The Quiet Harbour is a drama film.", "It was directed by Anna Berg."],
        ),
        Document(
            doc_id="p3",
            title="Lake Viren",
            text="Lake Viren is a lake in Finland.",
            sentences=["Lake Viren is a lake in Finland."],
        ),
    ]
)
UNITS = sentence_index(DOCUMENTS)


class FakeSentenceRetriever:
    """Returns a fixed sentence ranking, minus excluded units, and records each call."""

    def __init__(self, ranking: list[tuple[str, float]]) -> None:
        self.ranking = ranking
        self.calls: list[tuple[int, set[str]]] = []

    def search(
        self, question: Question, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        self.calls.append((k, set(exclude)))
        return [(u, s) for u, s in self.ranking if u not in set(exclude)][:k]


def pooled(ranking: list[tuple[str, float]], depth: int = 200) -> MaxPoolRetriever:
    return MaxPoolRetriever(FakeSentenceRetriever(ranking), DOCUMENTS, UNITS, depth=depth)


RANKING = [("p2#1", 0.9), ("p1#1", 0.8), ("p2#0", 0.7), ("p1#0", 0.6), ("p3#0", 0.5)]


# --------------------------------------------------------------------------- sentence units


def test_sentence_index_has_one_unit_per_sentence():
    assert UNITS.item_ids == ["p1#0", "p1#1", "p2#0", "p2#1", "p3#0"]


def test_sentence_unit_keeps_parent_title_and_its_own_text():
    unit = UNITS["p1#1"]
    assert (unit.title, unit.text, unit.sentences) == (
        "Anna Berg",
        "She was born in 1961.",
        ["She was born in 1961."],
    )


@pytest.mark.parametrize(("unit_id", "parent"), [("p1#0", "p1"), ("p03882#41", "p03882")])
def test_parent_id(unit_id, parent):
    assert parent_id(unit_id) == parent


# --------------------------------------------------------------------------- max-pooling


def test_passages_ranked_by_their_best_sentence():
    assert pooled(RANKING).search(QUESTION, 10) == [("p2", 0.9), ("p1", 0.8), ("p3", 0.5)]


def test_each_passage_appears_once_with_its_max_score():
    result = pooled(RANKING).search(QUESTION, 10)
    assert len({doc_id for doc_id, _ in result}) == len(result)
    assert dict(result)["p2"] == 0.9  # not 0.7 from its weaker sentence


def test_stops_at_k_passages():
    assert pooled(RANKING).search(QUESTION, 2) == [("p2", 0.9), ("p1", 0.8)]


def test_fewer_passages_than_k_returns_what_exists():
    assert [d for d, _ in pooled(RANKING[:2]).search(QUESTION, 10)] == ["p2", "p1"]


def test_searches_sentences_to_depth_but_at_least_k():
    retriever = pooled(RANKING, depth=3)
    retriever.search(QUESTION, 2)
    retriever.search(QUESTION, 5)
    assert [k for k, _ in retriever.inner.calls] == [3, 5]


def test_excluding_a_passage_excludes_all_its_sentences():
    retriever = pooled(RANKING)
    assert [d for d, _ in retriever.search(QUESTION, 10, exclude=["p2"])] == ["p1", "p3"]
    assert retriever.inner.calls[-1][1] == {"p2#0", "p2#1"}


def test_excluding_an_unknown_passage_is_harmless():
    assert [d for d, _ in pooled(RANKING).search(QUESTION, 10, exclude=["p9"])] == [
        "p2",
        "p1",
        "p3",
    ]


def test_retrieve_returns_whole_parent_passages():
    docs = pooled(RANKING).retrieve(QUESTION, 2)
    assert docs == [DOCUMENTS["p2"], DOCUMENTS["p1"]]


def test_depth_must_be_positive():
    with pytest.raises(ValueError, match="depth"):
        pooled(RANKING, depth=0)


# --------------------------------------------------------------------------- with real retrievers


def test_bm25_over_sentences_finds_the_passage_of_the_best_sentence():
    question = Question(qid="q", question="Who was born in 1961?", type="compositional")
    retriever = MaxPoolRetriever(BM25Retriever(UNITS), DOCUMENTS, UNITS)
    assert retriever.search(question, 1)[0][0] == "p1"


def test_hybrid_of_pooled_retrievers_returns_passage_ids():
    question = Question(qid="q", question="Who directed The Quiet Harbour?", type="compositional")
    lexical = MaxPoolRetriever(BM25Retriever(UNITS), DOCUMENTS, UNITS)
    fixed = pooled(RANKING)
    hybrid = HybridRetriever([lexical, fixed], DOCUMENTS)
    ids = [doc_id for doc_id, _ in hybrid.search(question, 10)]
    assert ids[0] == "p2"
    assert set(ids) <= set(DOCUMENTS.item_ids)
