"""Tests for the tokenizer and the hand-written BM25 retriever.

The scores are checked against hand-computed values and against `rank_bm25`. Stock
`BM25Okapi` uses a different idf (ln((N-df+0.5)/(df+0.5)) with an epsilon floor), so the
reference below overrides `_calc_idf` with the spec's always-positive idf. The `pack` test
compares the two on the real corpus.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from mhragbench.data.base import Answer, Document, Question
from mhragbench.data.loader import BaseIndex, load_jsonl
from mhragbench.retriever.bm25_retriever import BM25Retriever
from mhragbench.retriever.tokenizer import ENGLISH_STOP_WORDS, Tokenizer

PACK = Path(__file__).resolve().parents[1] / "data" / "course_pack_v1"


def doc(doc_id: str, text: str, title: str = "") -> Document:
    return Document(doc_id=doc_id, title=title, text=text, sentences=[])


def corpus(**texts: str) -> BaseIndex[Document]:
    return BaseIndex([doc(doc_id, text) for doc_id, text in texts.items()])


def question(text: str, qid: str = "q") -> Question:
    return Question(qid=qid, question=text, type="t")


def ids(results: list[tuple[str, float]]) -> list[str]:
    return [doc_id for doc_id, _ in results]


# a: 6 tokens, b: 3 tokens, c: 3 tokens  ->  N = 3, avgdl = 4
SMALL = {"a": "the cat sat on the mat", "b": "the dog sat", "c": "cats and dogs"}


@pytest.fixture
def small() -> BM25Retriever:
    return BM25Retriever(corpus(**SMALL))


# --------------------------------------------------------------------------- Tokenizer


def test_tokenizer_lowercases_and_splits_on_punctuation():
    assert Tokenizer().tokenize("Who directed Escape from L.A.?") == [
        "who",
        "directed",
        "escape",
        "from",
        "l",
        "a",
    ]


def test_tokenizer_strips_accents():
    assert Tokenizer().tokenize("ʿAḍud al-Dawla, Fannā") == ["adud", "al", "dawla", "fanna"]


def test_tokenizer_can_keep_accents():
    assert Tokenizer(strip_accents=False).tokenize("Fannā") == ["fannā"]


def test_tokenizer_keeps_stop_words_by_default():
    assert Tokenizer().tokenize("the cat") == ["the", "cat"]


def test_tokenizer_drops_stop_words_when_given():
    assert Tokenizer(stopwords=ENGLISH_STOP_WORDS).tokenize("The cat of the year") == [
        "cat",
        "year",
    ]


@pytest.mark.parametrize("text", ["", "   ", "?!.,"])
def test_tokenizer_empty_input_gives_no_tokens(text):
    assert Tokenizer().tokenize(text) == []


# --------------------------------------------------------------------------- validation


def test_rejects_empty_corpus():
    with pytest.raises(ValueError, match="no documents"):
        BM25Retriever(BaseIndex([]))


@pytest.mark.parametrize(("k1", "b"), [(-0.1, 0.75), (1.5, -0.1), (1.5, 1.1)])
def test_rejects_bad_parameters(k1, b):
    with pytest.raises(ValueError, match="must be"):
        BM25Retriever(corpus(**SMALL), k1=k1, b=b)


def test_index_text_includes_title_unless_disabled():
    d = doc("x", "a film", title="Escape from L.A.")
    assert "Escape" in BM25Retriever.index_text(_bare(include_title=True), d)
    assert "Escape" not in BM25Retriever.index_text(_bare(include_title=False), d)


def _bare(include_title: bool) -> BM25Retriever:
    """A retriever object without a built index, to test index_text alone."""
    r = BM25Retriever.__new__(BM25Retriever)
    r.include_title = include_title
    return r


# --------------------------------------------------------------------------- index statistics


def test_index_statistics(small):
    assert small.doc_len.tolist() == [6, 3, 3]
    assert small.avgdl == pytest.approx(4.0)
    idx, tf = small.postings["the"]
    assert idx.tolist() == [0, 1]
    assert tf.tolist() == [2, 1]
    idx, tf = small.postings["cat"]
    assert idx.tolist() == [0]
    assert tf.tolist() == [1]


def test_idf_uses_the_spec_formula(small):
    assert small.idf["the"] == pytest.approx(math.log(1 + (3 - 2 + 0.5) / (2 + 0.5)))
    assert small.idf["cat"] == pytest.approx(math.log(1 + (3 - 1 + 0.5) / (1 + 0.5)))


def test_idf_is_positive_for_a_term_in_every_document():
    retriever = BM25Retriever(corpus(a="common x", b="common y", c="common z"))
    assert retriever.idf["common"] > 0
    assert sorted(ids(retriever.search(question("common"), 10))) == ["a", "b", "c"]


def test_all_empty_documents_do_not_crash():
    retriever = BM25Retriever(corpus(a="?", b="!"))
    assert retriever.search(question("anything"), 5) == []


# --------------------------------------------------------------------------- scoring


def test_single_term_score_by_hand(small):
    idf = math.log(1 + 2.5 / 1.5)
    norm = 1 + 1.5 * (1 - 0.75 + 0.75 * 6 / 4)
    expected = idf * (1 * 2.5) / norm
    scores = small.scores(question("cat"))
    assert scores.shape == (3,)
    assert scores.tolist() == pytest.approx([expected, 0.0, 0.0])


def test_term_frequency_by_hand(small):
    # "the" occurs twice in a (6 tokens) and once in b (3 tokens). a's higher tf wins.
    idf = math.log(1 + 1.5 / 2.5)
    a = idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 6 / 4))
    b = idf * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 3 / 4))
    results = small.search(question("the"), 10)
    assert ids(results) == ["a", "b"]
    assert [s for _, s in results] == pytest.approx([a, b])


def test_length_normalisation_favours_the_shorter_document(small):
    # "sat" occurs once in a (6 tokens) and once in b (3 tokens). b wins because of |d|/avgdl.
    idf = math.log(1 + 1.5 / 2.5)
    a = idf * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 6 / 4))
    b = idf * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 3 / 4))
    results = small.search(question("sat"), 10)
    assert ids(results) == ["b", "a"]
    assert [s for _, s in results] == pytest.approx([b, a])


def test_scores_add_up_over_query_terms(small):
    combined = small.scores(question("cat sat"))
    separate = small.scores(question("cat")) + small.scores(question("sat"))
    assert combined.tolist() == pytest.approx(separate.tolist())


def test_repeated_query_term_counts_twice(small):
    once = small.scores(question("cat"))
    twice = small.scores(question("cat cat"))
    assert twice.tolist() == pytest.approx((2 * once).tolist())


def test_question_is_tokenized_like_the_documents(small):
    assert small.scores(question("CAT?!")).tolist() == pytest.approx(
        small.scores(question("cat")).tolist()
    )


@pytest.mark.parametrize("text", ["zzzz", "", "???", "unicorn zebra"])
def test_oov_or_empty_query_returns_nothing(small, text):
    assert small.scores(question(text)).tolist() == [0.0, 0.0, 0.0]
    assert small.search(question(text), 3) == []


def test_oov_terms_are_ignored_next_to_known_ones(small):
    assert small.scores(question("cat zzzz")).tolist() == pytest.approx(
        small.scores(question("cat")).tolist()
    )


def test_custom_k1_and_b_change_the_score():
    docs = corpus(**SMALL)
    default = BM25Retriever(docs).scores(question("the"))
    no_length_norm = BM25Retriever(docs, b=0.0).scores(question("the"))
    assert not np.allclose(default, no_length_norm)
    # with b = 0, length doesn't matter: a (tf=2) beats b (tf=1)
    assert no_length_norm[0] > no_length_norm[1]


# --------------------------------------------------------------------------- search / retrieve


def test_search_only_returns_matching_documents(small):
    assert ids(small.search(question("cat"), 10)) == ["a"]


def test_search_respects_k(small):
    assert ids(small.search(question("the sat"), 1)) == ["b"]


def test_ties_are_broken_by_doc_id():
    retriever = BM25Retriever(corpus(z="same words", y="same words", x="other"))
    assert ids(retriever.search(question("same"), 10)) == ["y", "z"]


def test_exclude_hides_documents_and_still_fills_k():
    retriever = BM25Retriever(corpus(a="cat cat", b="cat dog", c="cat dog bird"))
    full = ids(retriever.search(question("cat"), 3))
    masked = ids(retriever.search(question("cat"), 2, exclude={full[0]}))
    assert masked == full[1:]


def test_exclude_ignores_unknown_ids(small):
    assert ids(small.search(question("sat"), 2, exclude={"zzz"})) == ["b", "a"]


def test_exclude_everything_returns_nothing(small):
    assert small.search(question("the cat dogs"), 3, exclude={"a", "b", "c"}) == []


def test_retrieve_returns_documents_best_first(small):
    results = small.retrieve(question("sat"), 2)
    assert all(isinstance(d, Document) for d in results)
    assert [d.doc_id for d in results] == ["b", "a"]


def test_title_is_searchable():
    docs = BaseIndex([doc("x", "a film", title="Escape from L.A."), doc("y", "a book")])
    assert ids(BM25Retriever(docs).search(question("escape"), 5)) == ["x"]
    assert BM25Retriever(docs, include_title=False).search(question("escape"), 5) == []


def test_retrieved_ids_fit_the_answer_schema(small):
    retrieved = [d.doc_id for d in small.retrieve(question("the cat dogs"), 10)]
    assert Answer(qid="q", answer="", retrieved=retrieved).retrieved == retrieved


# --------------------------------------------------------------------------- rank_bm25 reference


@pytest.fixture
def spec_bm25():
    rank_bm25 = pytest.importorskip("rank_bm25")

    class SpecBM25(rank_bm25.BM25Okapi):
        """BM25Okapi with the spec's idf instead of the epsilon-floored one."""

        def _calc_idf(self, nd):
            for word, df in nd.items():
                self.idf[word] = math.log(1 + (self.corpus_size - df + 0.5) / (df + 0.5))

    return SpecBM25


def assert_matches_reference(retriever: BM25Retriever, spec_bm25, queries: list[str]) -> None:
    tokenized = [retriever.tokenizer.tokenize(retriever.index_text(d)) for d in retriever.documents]
    reference = spec_bm25(tokenized, k1=retriever.k1, b=retriever.b)
    for text in queries:
        expected = reference.get_scores(retriever.tokenizer.tokenize(text))
        actual = retriever.scores(question(text))
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, err_msg=text)


def test_matches_rank_bm25_on_a_small_corpus(spec_bm25):
    docs = corpus(
        a="The quick brown fox jumps over the lazy dog",
        b="A quick brown dog outpaces a quick fox",
        c="Lazy dogs sleep all day",
        d="Foxes and dogs are not friends, the fox said",
        e="Nothing in common here",
    )
    queries = ["quick fox", "lazy dog dog", "the", "zebra", "fox foxes dogs", ""]
    assert_matches_reference(BM25Retriever(docs), spec_bm25, queries)
    assert_matches_reference(BM25Retriever(docs, k1=0.9, b=0.4), spec_bm25, queries)


@pytest.mark.pack
@pytest.mark.skipif(not PACK.exists(), reason="course pack not downloaded")
def test_matches_rank_bm25_on_the_course_pack(spec_bm25):
    documents = BaseIndex(load_jsonl(str(PACK / "corpus.jsonl"), Document))
    questions = load_jsonl(str(PACK / "questions_dev.jsonl"), Question)[:10]
    retriever = BM25Retriever(documents)
    assert_matches_reference(retriever, spec_bm25, [q.question for q in questions])
