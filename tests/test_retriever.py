"""Tests for the embedder and retriever layers.

sentence-transformers is replaced by a fake module, and DenseRetriever gets a fake embedder with
fixed vectors, so these run without torch. The `slow` test loads the real embedder from the
example run config (run it with `pytest -m slow`). The FAISS tests are skipped when faiss is not
installed.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from mhragbench.data.schema import Answer, Document, Question
from mhragbench.embedder.base import EmbeddedDocument, EmbeddedQuestion
from mhragbench.embedder.simple_embedder import SimpleEmbedder
from mhragbench.retriever.dense_retriever import DenseRetriever

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO_ROOT / "starter" / "starter" / "example_run_config.yaml"
EMBEDDER = "BAAI/bge-small-en-v1.5"


def doc(doc_id: str, text: str = "") -> Document:
    return Document(doc_id=doc_id, title=doc_id, text=text or doc_id, sentences=[])


def question(qid: str, text: str = "who?") -> Question:
    return Question(qid=qid, question=text, type="t")


class FakeSentenceTransformer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.encoded: list[str] = []
        self.encode_kwargs: dict = {}

    def encode(self, text: str, **kwargs) -> np.ndarray:
        self.encoded.append(text)
        self.encode_kwargs = kwargs
        return np.array([3.0, 4.0], dtype=np.float64)  # float64 on purpose: embed must cast


@pytest.fixture
def fake_st(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def write_config(tmp_path: Path, embedder: str | None) -> str:
    data = yaml.safe_load(EXAMPLE_CONFIG.read_text(encoding="utf-8"))
    data["models"]["embedder"] = embedder
    path = tmp_path / "run_config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- SimpleEmbedder


def test_embedder_loads_model_named_in_config(tmp_path, fake_st):
    embedder = SimpleEmbedder(write_config(tmp_path, EMBEDDER))
    assert embedder.config.embedder_name == EMBEDDER
    assert embedder.model.name == EMBEDDER


def test_embedder_without_embedder_in_config_raises(tmp_path, fake_st):
    with pytest.raises(ValueError, match=r"models\.embedder"):
        SimpleEmbedder(write_config(tmp_path, None))


def test_embed_document_returns_embedded_document(tmp_path, fake_st):
    embedder = SimpleEmbedder(write_config(tmp_path, EMBEDDER))
    result = embedder.embed_document(doc("doc_1", "sina is a good boy"))
    assert isinstance(result, EmbeddedDocument)
    assert result.doc_id == "doc_1"
    assert result.embedding.dtype == np.float32
    assert result.embedding.shape == (2,)
    assert embedder.model.encoded == ["sina is a good boy"]


def test_embed_question_returns_embedded_question(tmp_path, fake_st):
    embedder = SimpleEmbedder(write_config(tmp_path, EMBEDDER))
    result = embedder.embed_question(question("q1", "who is a good boy?"))
    assert isinstance(result, EmbeddedQuestion)
    assert result.qid == "q1"
    assert result.embedding.dtype == np.float32
    assert embedder.model.encoded == ["who is a good boy?"]


@pytest.mark.parametrize("method", ["embed_document", "embed_question"])
def test_embed_asks_for_normalised_vectors(tmp_path, fake_st, method):
    embedder = SimpleEmbedder(write_config(tmp_path, EMBEDDER))
    item = doc("doc_1") if method == "embed_document" else question("q1")
    getattr(embedder, method)(item)
    assert embedder.model.encode_kwargs["normalize_embeddings"] is True


@pytest.mark.slow
def test_embed_with_real_model():
    embedder = SimpleEmbedder(str(EXAMPLE_CONFIG))
    q = embedder.embed_question(question("q", "Who directed Escape from L.A.?")).embedding
    b = embedder.embed_document(doc("b", "Escape from L.A. was directed by John Carpenter."))
    c = embedder.embed_document(doc("c", "Bananas are rich in potassium."))
    assert q.shape == (384,)
    assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-5)
    assert q @ b.embedding > q @ c.embedding


# --------------------------------------------------------------------------- DenseRetriever


class FakeEmbedder:
    """Returns a fixed vector for each question id."""

    def __init__(self, questions: dict[str, tuple[float, ...]]) -> None:
        self.questions = questions

    def embed_document(self, document: Document) -> EmbeddedDocument:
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
        [doc(doc_id) for doc_id in vectors],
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
        [doc("b", "text of b"), doc("a", "text of a")],
        FakeEmbedder({"q": (0, 1)}),
    )
    top = retriever.retrieve(question("q"), 1)[0]
    assert (top.doc_id, top.text) == ("b", "text of b")


def test_retrieve_k_larger_than_corpus_returns_everything_once(faiss):
    retriever = make_retriever(VECTORS, {"q": (1, 0)})
    assert [d.doc_id for d in retriever.retrieve(question("q"), 10)] == ["a", "b", "c"]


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
    DenseRetriever([doc_a], [doc("a")], FakeEmbedder({}))
    assert doc_a.embedding.tolist() == [3, 4]


def test_index_accepts_float64_embeddings(faiss):
    doc_a = EmbeddedDocument(doc_id="a", embedding=np.array([1.0, 0.0]))
    assert DenseRetriever([doc_a], [doc("a")], FakeEmbedder({})).index.ntotal == 1


def test_index_rejects_no_embeddings(faiss):
    with pytest.raises(ValueError, match="no documents"):
        DenseRetriever([], [doc("a")], FakeEmbedder({}))


def test_index_rejects_no_documents(faiss):
    with pytest.raises(ValueError, match="not available"):
        DenseRetriever([embedded("a", 1, 0)], [], FakeEmbedder({}))


def test_index_rejects_duplicate_embedding_ids(faiss):
    with pytest.raises(ValueError, match="duplicate"):
        DenseRetriever([embedded("a", 1, 0), embedded("a", 0, 1)], [doc("a")], FakeEmbedder({}))


def test_index_rejects_duplicate_document_ids(faiss):
    with pytest.raises(ValueError, match="duplicate"):
        DenseRetriever([embedded("a", 1, 0)], [doc("a"), doc("a")], FakeEmbedder({}))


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
            [doc(i) for i in document_ids],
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
    docs = [EmbeddedDocument(doc_id=str(i), embedding=e) for i, e in enumerate(embeddings)]
    with pytest.raises(ValueError, match="1-D"):
        DenseRetriever(docs, [doc(str(i)) for i in range(len(docs))], FakeEmbedder({}))
