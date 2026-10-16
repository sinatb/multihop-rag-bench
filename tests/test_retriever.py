"""Tests for the retriever layer.

sentence-transformers is replaced by a fake module so these run without torch. The `slow` test
loads the real embedder from the example run config (run it with `pytest -m slow`).
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from mhragbench.retriever.simple_embedder import SimpleEmbedder

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO_ROOT / "starter" / "starter" / "example_run_config.yaml"
EMBEDDER = "BAAI/bge-small-en-v1.5"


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


def test_embed_returns_float32_vector(tmp_path, fake_st):
    vector = SimpleEmbedder(write_config(tmp_path, EMBEDDER)).embed("who?")
    assert vector.dtype == np.float32
    assert vector.shape == (2,)


def test_embed_asks_for_normalised_vectors(tmp_path, fake_st):
    embedder = SimpleEmbedder(write_config(tmp_path, EMBEDDER))
    embedder.embed("who?")
    assert embedder.model.encode_kwargs["normalize_embeddings"] is True


@pytest.mark.slow
def test_embed_with_real_model():
    embedder = SimpleEmbedder(str(EXAMPLE_CONFIG))
    a = embedder.embed("Who directed Escape from L.A.?")
    b = embedder.embed("Escape from L.A. was directed by John Carpenter.")
    c = embedder.embed("Bananas are rich in potassium.")
    assert a.shape == (384,)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    assert a @ b > a @ c
