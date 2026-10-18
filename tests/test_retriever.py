"""Tests for the retriever layer.

sentence-transformers is replaced by a fake module so these run without torch. The `slow` test
loads the real embedder from the example run config (run it with `pytest -m slow`). The FAISS
index tests are skipped when faiss is not installed.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from mhragbench.data.schema import Document
from mhragbench.embedder.base import EmbeddedDocument
from mhragbench.embedder.simple_embedder import SimpleEmbedder
from mhragbench.retriever.dense_retriever import DenseRetriever

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO_ROOT / "starter" / "starter" / "example_run_config.yaml"
EMBEDDER = "BAAI/bge-small-en-v1.5"


def doc(doc_id: str, text: str) -> Document:
    return Document(doc_id=doc_id, title=doc_id, text=text, sentences=[text])


class FakeSentenceTransformer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.encode_kwargs: dict = {}

    def encode(self, text: str, **kwargs) -> np.ndarray:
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


def test_embed_returns_embedded_document(tmp_path, fake_st):
    result = SimpleEmbedder(write_config(tmp_path, EMBEDDER)).embed(doc("doc_1", "who?"))
    assert isinstance(result, EmbeddedDocument)
    assert result.doc_id == "doc_1"
    assert result.embedding.dtype == np.float32
    assert result.embedding.shape == (2,)


def test_embed_asks_for_normalised_vectors(tmp_path, fake_st):
    embedder = SimpleEmbedder(write_config(tmp_path, EMBEDDER))
    embedder.embed(doc("doc_1", "who?"))
    assert embedder.model.encode_kwargs["normalize_embeddings"] is True


@pytest.mark.slow
def test_embed_with_real_model():
    embedder = SimpleEmbedder(str(EXAMPLE_CONFIG))
    a = embedder.embed(doc("a", "Who directed Escape from L.A.?")).embedding
    b = embedder.embed(doc("b", "Escape from L.A. was directed by John Carpenter.")).embedding
    c = embedder.embed(doc("c", "Bananas are rich in potassium.")).embedding
    assert a.shape == (384,)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    assert a @ b > a @ c


# --------------------------------------------------------------------------- DenseRetriever index


def embedded(doc_id: str, *values: float) -> EmbeddedDocument:
    return EmbeddedDocument(doc_id=doc_id, embedding=np.array(values, dtype=np.float32))


@pytest.fixture
def faiss():
    return pytest.importorskip("faiss")


def test_index_holds_every_document(faiss):
    retriever = DenseRetriever([embedded("a", 1, 0, 0), embedded("b", 0, 1, 0)])
    assert isinstance(retriever.index, faiss.IndexFlatIP)
    assert retriever.index.ntotal == 2
    assert retriever.dim == 3
    assert retriever.doc_ids == ["a", "b"]


def test_index_rows_follow_input_order(faiss):
    retriever = DenseRetriever([embedded("a", 1, 0), embedded("b", 0, 1)])
    _, rows = retriever.index.search(np.array([[0, 1]], dtype=np.float32), 2)
    assert [retriever.doc_ids[i] for i in rows[0]] == ["b", "a"]


def test_index_scores_are_cosine_even_for_unnormalised_vectors(faiss):
    retriever = DenseRetriever([embedded("a", 3, 4), embedded("b", 10, 0)])
    scores, rows = retriever.index.search(np.array([[1, 0]], dtype=np.float32), 2)
    assert [retriever.doc_ids[i] for i in rows[0]] == ["b", "a"]
    assert scores[0] == pytest.approx([1.0, 0.6])


def test_index_does_not_modify_input_embeddings(faiss):
    doc_a = embedded("a", 3, 4)
    DenseRetriever([doc_a])
    assert doc_a.embedding.tolist() == [3, 4]


def test_index_accepts_float64_embeddings(faiss):
    doc_a = EmbeddedDocument(doc_id="a", embedding=np.array([1.0, 0.0]))
    assert DenseRetriever([doc_a]).index.ntotal == 1


def test_index_rejects_no_documents(faiss):
    with pytest.raises(ValueError, match="no documents"):
        DenseRetriever([])


def test_index_rejects_duplicate_doc_ids(faiss):
    with pytest.raises(ValueError, match="duplicate"):
        DenseRetriever([embedded("a", 1, 0), embedded("a", 0, 1)])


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
        DenseRetriever(docs)
