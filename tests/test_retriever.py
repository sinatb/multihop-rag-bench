"""Tests for the embedder and retriever layers.

sentence-transformers is replaced by a fake module, and DenseRetriever gets a fake embedder with
fixed vectors, so these run without torch. The `slow` test loads the real embedder (run it with
`pytest -m slow`). The FAISS tests are skipped when faiss is not installed.
"""

import sys
import types

import numpy as np
import pytest

from mhragbench.data.base import Answer, Document, Question
from mhragbench.data.loader import BaseIndex
from mhragbench.embedder.base import EmbeddedDocument, EmbeddedQuestion
from mhragbench.embedder.simple_embedder import SimpleEmbedder
from mhragbench.retriever.dense_retriever import DenseRetriever

EMBEDDER = "BAAI/bge-small-en-v1.5"


def doc(doc_id: str, text: str = "") -> Document:
    return Document(doc_id=doc_id, title=doc_id, text=text or doc_id, sentences=[])


def docs(*doc_ids: str) -> BaseIndex[Document]:
    return BaseIndex([doc(doc_id) for doc_id in doc_ids])


def question(qid: str, text: str = "who?") -> Question:
    return Question(qid=qid, question=text, type="t")


class FakeSentenceTransformer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.encoded: list[str] = []
        self.encode_kwargs: dict = {}

    def encode(self, text: str | list[str], **kwargs) -> np.ndarray:
        self.encode_kwargs = kwargs
        self.calls = getattr(self, "calls", 0) + 1
        texts = [text] if isinstance(text, str) else text
        self.encoded.extend(texts)
        # float64 on purpose: embed must cast; row i is [i + 3, 4] so rows are distinguishable
        rows = np.array([[i + 3.0, 4.0] for i in range(len(texts))], dtype=np.float64)
        return rows[0] if isinstance(text, str) else rows


@pytest.fixture
def fake_st(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


# --------------------------------------------------------------------------- SimpleEmbedder


def test_embedder_loads_named_model(fake_st):
    embedder = SimpleEmbedder(EMBEDDER)
    assert embedder.model.name == EMBEDDER


def test_embedder_without_name_raises(fake_st):
    with pytest.raises(ValueError, match="No embedder"):
        SimpleEmbedder(None)


def test_embed_documents_returns_embedded_documents(fake_st):
    embedder = SimpleEmbedder(EMBEDDER)
    [result] = embedder.embed_documents([doc("doc_1", "sina is a good boy")])
    assert isinstance(result, EmbeddedDocument)
    assert result.doc_id == "doc_1"
    assert result.embedding.dtype == np.float32
    assert result.embedding.shape == (2,)
    assert embedder.model.encoded == ["sina is a good boy"]


def test_embed_question_returns_embedded_question(fake_st):
    embedder = SimpleEmbedder(EMBEDDER)
    result = embedder.embed_question(question("q1", "who is a good boy?"))
    assert isinstance(result, EmbeddedQuestion)
    assert result.qid == "q1"
    assert result.embedding.dtype == np.float32
    assert embedder.model.encoded == ["who is a good boy?"]


@pytest.mark.parametrize("method", ["embed_documents", "embed_question"])
def test_embed_asks_for_normalised_vectors(fake_st, method):
    embedder = SimpleEmbedder(EMBEDDER)
    item = [doc("doc_1")] if method == "embed_documents" else question("q1")
    getattr(embedder, method)(item)
    assert embedder.model.encode_kwargs["normalize_embeddings"] is True


def test_embed_documents_is_one_batched_call(fake_st):
    embedder = SimpleEmbedder(EMBEDDER, batch_size=16)
    docs = [doc(f"doc_{i}", f"text {i}") for i in range(3)]
    result = embedder.embed_documents(docs)
    assert embedder.model.calls == 1
    assert embedder.model.encoded == ["text 0", "text 1", "text 2"]
    assert embedder.model.encode_kwargs["batch_size"] == 16
    assert embedder.model.encode_kwargs["normalize_embeddings"] is True
    # each vector goes to its own document, in order
    assert [r.doc_id for r in result] == ["doc_0", "doc_1", "doc_2"]
    assert [r.embedding[0] for r in result] == [3.0, 4.0, 5.0]
    assert all(r.embedding.dtype == np.float32 for r in result)


def test_embed_documents_with_title(fake_st):
    embedder = SimpleEmbedder(EMBEDDER, include_title=True)
    embedder.embed_documents([doc("doc_1", "he was born in 1961")])
    assert embedder.model.encoded == ["doc_1: he was born in 1961"]


def test_embed_documents_empty(fake_st):
    embedder = SimpleEmbedder(EMBEDDER)
    assert embedder.embed_documents([]) == []
    assert getattr(embedder.model, "calls", 0) == 0


@pytest.mark.slow
def test_embed_with_real_model():
    embedder = SimpleEmbedder(EMBEDDER)
    q = embedder.embed_question(question("q", "Who directed Escape from L.A.?")).embedding
    texts = ["Escape from L.A. was directed by John Carpenter.", "Bananas are rich in potassium."]
    b, c = (r.embedding for r in embedder.embed_documents([doc("b", texts[0]), doc("c", texts[1])]))
    assert q.shape == (384,)
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-5)
    assert q @ b > q @ c
    # batching does not change the vectors
    [alone] = embedder.embed_documents([doc("b", texts[0])])
    np.testing.assert_allclose(alone.embedding, b, atol=1e-5)


class FakeEmbedder:
    """Returns a fixed vector for each question id."""

    def __init__(self, questions: dict[str, tuple[float, ...]]) -> None:
        self.questions = questions

    def embed_documents(self, documents: list[Document]) -> list[EmbeddedDocument]:
        raise AssertionError("the retriever should not embed documents")

    def embed_question(self, question: Question) -> EmbeddedQuestion:
        vector = np.array(self.questions[question.qid], dtype=np.float32)
        return EmbeddedQuestion(qid=question.qid, embedding=vector)


def embedded(doc_id: str, *values: float) -> EmbeddedDocument:
    return EmbeddedDocument(doc_id=doc_id, embedding=np.array(values, dtype=np.float32))


def make_retriever(
    vectors: dict[str, tuple[float, ...]], questions: dict[str, tuple[float, ...]] | None = None
) -> DenseRetriever:
    return DenseRetriever(
        [embedded(doc_id, *v) for doc_id, v in vectors.items()],
        docs(*vectors),
        FakeEmbedder(questions or {}),
    )


# a, b, c sit at 0, 45 and 90 degrees from the x axis
VECTORS = {"a": (1, 0), "b": (1, 1), "c": (0, 1)}


@pytest.fixture
def faiss():
    return pytest.importorskip("faiss")


def test_index_holds_every_document(faiss):
    retriever = make_retriever({"a": (1, 0, 0), "b": (0, 1, 0)})
    assert isinstance(retriever.index, faiss.IndexFlatIP)
    assert retriever.index.ntotal == 2
    assert retriever.dim == 3
    assert retriever.emb_doc_ids == ["a", "b"]


def test_search_returns_ids_and_cosine_scores_best_first(faiss):
    retriever = make_retriever(VECTORS, {"q": (1, 0)})
    results = retriever.search(question("q"), 3)
    assert [doc_id for doc_id, _ in results] == ["a", "b", "c"]
    assert [score for _, score in results] == pytest.approx([1.0, 2**-0.5, 0.0], abs=1e-6)


def test_search_normalises_the_question_vector(faiss):
    retriever = make_retriever(VECTORS, {"q": (0, 50)})
    assert retriever.search(question("q"), 1)[0][1] == pytest.approx(1.0)


def test_retrieve_returns_documents_best_first(faiss):
    retriever = make_retriever(VECTORS, {"q": (0, 1)})
    results = retriever.retrieve(question("q"), 2)
    assert all(isinstance(d, Document) for d in results)
    assert [d.doc_id for d in results] == ["c", "b"]


def test_retrieve_looks_documents_up_by_id_not_position(faiss):
    # documents are passed in a different order from the embeddings
    retriever = DenseRetriever(
        [embedded("a", 1, 0), embedded("b", 0, 1)],
        BaseIndex([doc("b", "text of b"), doc("a", "text of a")]),
        FakeEmbedder({"q": (0, 1)}),
    )
    top = retriever.retrieve(question("q"), 1)[0]
    assert (top.doc_id, top.text) == ("b", "text of b")


def test_retrieve_k_larger_than_corpus_returns_everything_once(faiss):
    retriever = make_retriever(VECTORS, {"q": (1, 0)})
    assert [d.doc_id for d in retriever.retrieve(question("q"), 10)] == ["a", "b", "c"]


def test_search_excludes_masked_ids_and_still_fills_k(faiss):
    retriever = make_retriever(VECTORS, {"q": (1, 0)})
    results = retriever.search(question("q"), 2, exclude={"a"})
    assert [doc_id for doc_id, _ in results] == ["b", "c"]


def test_retrieve_ignores_unknown_ids_in_mask(faiss):
    retriever = make_retriever(VECTORS, {"q": (1, 0)})
    ids = [d.doc_id for d in retriever.retrieve(question("q"), 1, exclude={"zzz", "b"})]
    assert ids == ["a"]


def test_retrieve_mask_everything_returns_nothing(faiss):
    retriever = make_retriever(VECTORS, {"q": (1, 0)})
    assert retriever.retrieve(question("q"), 3, exclude={"a", "b", "c"}) == []


def test_retrieve_ids_fit_the_answer_schema(faiss):
    retriever = make_retriever(VECTORS, {"q": (1, 0)})
    ids = [d.doc_id for d in retriever.retrieve(question("q"), 10)]
    assert Answer(qid="q", answer="", retrieved=ids).retrieved == ids


def test_search_rejects_question_of_wrong_size(faiss):
    retriever = make_retriever(VECTORS, {"q": (1, 0, 0)})
    with pytest.raises(ValueError, match="size 3"):
        retriever.search(question("q"), 1)


def test_index_does_not_modify_input_embeddings(faiss):
    doc_a = embedded("a", 3, 4)
    DenseRetriever([doc_a], docs("a"), FakeEmbedder({}))
    assert doc_a.embedding.tolist() == [3, 4]


def test_index_accepts_float64_embeddings(faiss):
    doc_a = EmbeddedDocument(doc_id="a", embedding=np.array([1.0, 0.0]))
    assert DenseRetriever([doc_a], docs("a"), FakeEmbedder({})).index.ntotal == 1


def test_index_rejects_no_embeddings(faiss):
    with pytest.raises(ValueError, match="no documents"):
        DenseRetriever([], docs("a"), FakeEmbedder({}))


def test_index_rejects_no_documents(faiss):
    with pytest.raises(ValueError, match="not available"):
        DenseRetriever([embedded("a", 1, 0)], docs(), FakeEmbedder({}))


def test_index_rejects_duplicate_embedding_ids(faiss):
    with pytest.raises(ValueError, match="duplicate"):
        DenseRetriever([embedded("a", 1, 0), embedded("a", 0, 1)], docs("a"), FakeEmbedder({}))


@pytest.mark.parametrize(
    ("embedding_ids", "document_ids"),
    [
        (["a", "b"], ["a"]),  # embedding without a document
        (["a"], ["a", "b"]),  # document without an embedding
        (["a", "b"], ["a", "c"]),  # same count, different ids
    ],
)
def test_index_rejects_mismatched_ids(faiss, embedding_ids, document_ids):
    with pytest.raises(ValueError, match="differ"):
        DenseRetriever(
            [embedded(i, 1, 0) for i in embedding_ids],
            docs(*document_ids),
            FakeEmbedder({}),
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        [np.zeros(2), np.zeros(3)],  # different sizes
        [np.zeros((1, 2)), np.zeros((1, 2))],  # not 1-D
    ],
)
def test_index_rejects_bad_shapes(faiss, embeddings):
    emb = [EmbeddedDocument(doc_id=str(i), embedding=e) for i, e in enumerate(embeddings)]
    with pytest.raises(ValueError, match="1-D"):
        DenseRetriever(emb, docs(*(str(i) for i in range(len(emb)))), FakeEmbedder({}))
