"""Tests for the pipelines and build_pipeline.

The LLM client and sentence-transformers are replaced by fake modules, and the pipeline reads a
tiny course pack written to a temp dir, so nothing here needs torch or a model.
"""

import sys
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from mhragbench.data.base import Answer, Document, Label, Question
from mhragbench.data.loader import load_jsonl, write_jsonl
from mhragbench.pipeline.base import Pipeline
from mhragbench.pipeline.closed_book_pipeline import ClosedBookPipeline
from mhragbench.pipeline.dense_pipeline import DensePipeline
from mhragbench.pipeline.oracle_pipeline import OraclePipeline
from mhragbench.pipeline.pipeline_generator import build_pipeline
from mhragbench.utils.config import LLMConfig, RetrievalConfig, parse_config

SYSTEM_PROMPT = "Answer with a short phrase only."
DOCUMENTS = [
    Document(doc_id="p1", title="Sina", text="sina is a good boy", sentences=[]),
    Document(doc_id="p2", title="Boat", text="a boat is not a boy", sentences=[]),
    Document(doc_id="p3", title="Cat", text="a cat is a cat", sentences=[]),
]
QUESTIONS = [
    Question(qid="q1", question="Who is a good boy?", type="compositional"),
    Question(qid="q2", question="Is a boat a boy?", type="comparison"),
]
LABELS = [
    Label(qid="q1", answer="sina", gold_doc_ids=["p1", "p3"], type="compositional"),
    Label(qid="q2", answer="no", gold_doc_ids=["p2"], type="comparison"),
]


class FakeClient:
    instances: ClassVar[list["FakeClient"]] = []

    def __init__(self, model: str) -> None:
        self.model = model
        self.calls: list[tuple[str, str]] = []
        FakeClient.instances.append(self)

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return "Answer: sina"


class FakeSentenceTransformer:
    def __init__(self, name: str) -> None:
        self.name = name

    def encode(self, text: str, **kwargs) -> np.ndarray:
        # one axis per keyword, so retrieval order is predictable
        return np.array([text.count("good"), text.count("boat"), text.count("cat")], dtype=float)


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    FakeClient.instances = []
    client_module = types.ModuleType("mhragbench.generator.transformers_client")
    client_module.TransformersClient = FakeClient
    monkeypatch.setitem(sys.modules, "mhragbench.generator.transformers_client", client_module)
    st_module = types.ModuleType("sentence_transformers")
    st_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_module)


@pytest.fixture
def data_dir(tmp_path: Path) -> str:
    write_jsonl(str(tmp_path / "corpus.jsonl"), DOCUMENTS)
    write_jsonl(str(tmp_path / "questions_dev.jsonl"), QUESTIONS)
    return str(tmp_path)


@pytest.fixture
def prompt_file(tmp_path: Path) -> str:
    path = tmp_path / "strict.txt"
    path.write_text(SYSTEM_PROMPT + "\n", encoding="utf-8")
    return str(path)


def make_config(prompt_file: str, embedder: str | None = None, k: int | None = None) -> LLMConfig:
    return LLMConfig(
        system_name="closed_book",
        model_name="Qwen/Qwen3-8B",
        split="dev",
        model_temp=0.0,
        embedder_name=embedder,
        reranker_name=None,
        retrieval_conf=(
            None if k is None else RetrievalConfig(unit="passage", method="dense", k=k)
        ),
        max_context_tokens=1800,
        prompt_file=prompt_file,
    )


# --------------------------------------------------------------------------- init


def test_closed_book_pipeline_has_no_embedder_or_retriever(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(prompt_file), data_dir)
    assert pipeline.embedder is None
    assert pipeline.retriever is None
    assert pipeline.generator.system_prompt == SYSTEM_PROMPT
    assert FakeClient.instances[0].model == "Qwen/Qwen3-8B"


def test_pipeline_loads_corpus_and_split(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(prompt_file), data_dir)
    assert pipeline.documents_index.item_ids == ["p1", "p2", "p3"]
    assert pipeline.questions_index.item_ids == ["q1", "q2"]


def test_build_pipeline_picks_type_from_retrieval(data_dir, prompt_file):
    write_jsonl(str(Path(data_dir) / "labels_dev.jsonl"), LABELS)
    assert isinstance(build_pipeline(make_config(prompt_file), data_dir), ClosedBookPipeline)
    assert isinstance(build_pipeline(make_oracle_config(prompt_file), data_dir), OraclePipeline)


def test_build_pipeline_picks_dense(data_dir, prompt_file):
    pytest.importorskip("faiss")
    config = make_config(prompt_file, embedder="fake-embedder", k=2)
    assert isinstance(build_pipeline(config, data_dir), DensePipeline)


def test_pipeline_is_abstract(data_dir, prompt_file):
    with pytest.raises(TypeError):
        Pipeline(make_config(prompt_file), data_dir)


def test_retrieval_without_embedder_raises(data_dir, prompt_file):
    with pytest.raises(ValueError, match=r"models\.embedder"):
        build_pipeline(make_config(prompt_file, k=2), data_dir)


def test_missing_prompt_file_raises(data_dir, tmp_path):
    with pytest.raises(FileNotFoundError):
        build_pipeline(make_config(str(tmp_path / "nope.txt")), data_dir)


def test_missing_split_raises(data_dir, prompt_file):
    config = make_config(prompt_file).model_copy(update={"split": "hidden"})
    with pytest.raises(FileNotFoundError):
        build_pipeline(config, data_dir)


# --------------------------------------------------------------------------- run


def test_closed_book_run_answers_every_question(data_dir, prompt_file):
    answers = build_pipeline(make_config(prompt_file), data_dir).run()
    assert answers == [
        Answer(qid="q1", answer="sina", retrieved=[]),
        Answer(qid="q2", answer="sina", retrieved=[]),
    ]
    assert all("Context" not in user for _, user in FakeClient.instances[0].calls)


def test_dense_run_retrieves_top_k(data_dir, prompt_file):
    pytest.importorskip("faiss")
    config = make_config(prompt_file, embedder="fake-embedder", k=2)
    answers = build_pipeline(config, data_dir).run()
    assert [a.qid for a in answers] == ["q1", "q2"]
    assert [a.retrieved[0] for a in answers] == ["p1", "p2"]
    assert all(len(a.retrieved) == 2 for a in answers)
    assert "[p1] Sina" in FakeClient.instances[0].calls[0][1]


def test_save_writes_answers_as_jsonl(data_dir, prompt_file, tmp_path):
    answers = build_pipeline(make_config(prompt_file), data_dir).run()
    path = tmp_path / "runs" / "closed_book" / "predictions.jsonl"
    Pipeline.save(str(path), answers)
    assert load_jsonl(str(path), Answer) == answers


# --------------------------------------------------------------------------- oracle


def make_oracle_config(prompt_file: str) -> LLMConfig:
    return make_config(prompt_file).model_copy(
        update={"system_name": "oracle_context", "retrieval_conf": RetrievalConfig(unit="passage", method="oracle")}
    )


def test_oracle_run_uses_gold_docs_as_context(data_dir, prompt_file):
    write_jsonl(str(Path(data_dir) / "labels_dev.jsonl"), LABELS)
    pipeline = build_pipeline(make_oracle_config(prompt_file), data_dir)
    assert pipeline.embedder is None
    assert pipeline.retriever is None
    answers = pipeline.run()
    assert [a.retrieved for a in answers] == [["p1", "p3"], ["p2"]]
    assert "[p3] Cat" in FakeClient.instances[0].calls[0][1]


def test_oracle_without_labels_raises(data_dir, prompt_file):
    with pytest.raises(ValueError, match="gold labels"):
        build_pipeline(make_oracle_config(prompt_file), data_dir)


def test_retrieval_k_required_unless_oracle():
    with pytest.raises(ValueError, match="k is required"):
        RetrievalConfig(unit="passage", method="dense")
    oracle = RetrievalConfig(unit="passage", method="oracle")
    assert oracle.is_oracle
    assert oracle.k is None
    assert not RetrievalConfig(unit="passage", method="bm25", k=5).is_oracle


def test_retrieval_method_is_required_and_checked():
    with pytest.raises(ValueError):
        RetrievalConfig(unit="passage", k=5)
    with pytest.raises(ValueError):
        RetrievalConfig(unit="passage", method="bm52", k=5)


@pytest.mark.parametrize("name", ["closed_book", "oracle_context", "dense_rag"])
def test_shipped_configs_parse(name):
    config = parse_config(str(Path(__file__).parents[1] / "configs" / f"{name}.yml"))
    assert config.system_name == name
    assert Path(Path(__file__).parents[1] / config.prompt_file).exists()
