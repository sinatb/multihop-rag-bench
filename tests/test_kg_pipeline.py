"""Tests for the GraphRAG pipeline: `method: graph` in RetrievalPipeline.

These tests are written before the code (TDD). They pin down this behaviour:

- `build_pipeline` sends `method: graph` to `RetrievalPipeline`.
- The pipeline loads `KnowledgeGraph.from_jsonl(graph.kg_path)` and builds
  `self.graph_retriever = GraphRetriever(graph, documents, hops=..., max_neighbors=...,
  max_triples=...)` from `settings.graph`. Other methods have `self.graph_retriever = None`.
- `fuse_with_hybrid: true`: `self.retriever = HybridRetriever([dense, bm25, graph_retriever])`,
  which needs an embedder. `false`: `self.retriever = graph_retriever`, which does not.
- The generator gets `fact_limit = graph.max_fact_tokens`; other methods get None.
- `answer()` for a graph pipeline:
      context = self.retriever.retrieve(question, k, exclude)
      facts = rank_facts(self.graph_retriever.facts(question, exclude), question.question)
      answer = self.generator.generate(question, context, facts)
  and sets `answer.debug.seeds` to `self.graph_retriever.seeds(question)`.
- Gold masking hides gold passages from the passages and from the facts.

As in test_pipeline.py, the LLM and sentence-transformers are fake modules and the course
pack is a tiny one written to a temp dir.
"""

import json
import sys
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from mhragbench.data.base import Document, Label, Question
from mhragbench.data.loader import write_jsonl
from mhragbench.kg.base import Fact, Triple
from mhragbench.kg.verbalize import verbalize
from mhragbench.pipeline.base import Pipeline
from mhragbench.pipeline.pipeline_generator import build_pipeline
from mhragbench.pipeline.retrieval_pipeline import RetrievalPipeline
from mhragbench.retriever.bm25_retriever import BM25Retriever
from mhragbench.retriever.dense_retriever import DenseRetriever
from mhragbench.retriever.fusion import HybridRetriever
from mhragbench.retriever.graph_retriever import GraphRetriever
from mhragbench.utils.config import GraphConfig, LLMConfig, RetrievalConfig

SYSTEM_PROMPT = "Answer with a short phrase only."

# Each text has one of the fake embedder's keywords (good, boat, cat), so no vector is zero.
DOCUMENTS = [
    Document(
        doc_id="p1",
        title="Escape from L.A.",
        text="Escape from L.A. is a good film directed by John Carpenter.",
        sentences=[],
    ),
    Document(
        doc_id="p2",
        title="John Carpenter",
        text="John Carpenter was born on January 16, 1948 and has a boat.",
        sentences=[],
    ),
    Document(doc_id="p3", title="Cat", text="a cat is a cat", sentences=[]),
]
QUESTIONS = [
    Question(
        qid="q1",
        question="When was the director of the good film Escape from L.A. born?",
        type="compositional",
    ),
    Question(qid="q2", question="Is a cat a boat?", type="comparison"),  # no graph entity
]
LABELS = [
    Label(qid="q1", answer="January 16, 1948", gold_doc_ids=["p1", "p2"], type="compositional"),
    Label(qid="q2", answer="no", gold_doc_ids=["p3"], type="comparison"),
]


def t(subject: str, relation: str, obj: str, doc: str) -> Triple:
    return Triple(subject=subject, relation=relation, object=obj, source_doc_id=doc)


# BFS order is K3, K1 (file order), then K2 at hop 2. Ranking for q1 puts "director" first,
# because it shares a word with the question.
K1 = t("Escape from L.A.", "director", "John Carpenter", "p1")
K2 = t("John Carpenter", "date of birth", "January 16, 1948", "p2")
K3 = t("Escape from L.A.", "publication date", "1996", "p1")
TRIPLES = [K3, K1, K2]


class FakeClient:
    instances: ClassVar[list["FakeClient"]] = []

    response = "Answer: 1948"

    def __init__(self, model: str, max_tokens: int = 32) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.calls: list[tuple[str, str]] = []
        FakeClient.instances.append(self)

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.response

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class FakeSentenceTransformer:
    def __init__(self, name: str) -> None:
        self.name = name

    def encode(self, text: str | list[str], **kwargs) -> np.ndarray:
        if isinstance(text, list):
            return np.stack([self.encode(t, **kwargs) for t in text])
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
    write_jsonl(str(tmp_path / "labels_dev.jsonl"), LABELS)
    write_jsonl(str(tmp_path / "kg.jsonl"), TRIPLES)
    return str(tmp_path)


@pytest.fixture
def prompt_file(tmp_path: Path) -> str:
    path = tmp_path / "graph.txt"
    path.write_text(SYSTEM_PROMPT + "\n", encoding="utf-8")
    return str(path)


def make_config(
    data_dir: str,
    prompt_file: str,
    fuse: bool = False,
    embedder: str | None = None,
    k: int = 2,
    method: str = "graph",
    **graph: object,
) -> LLMConfig:
    return LLMConfig(
        system_name="graph_rag",
        model_name="Qwen/Qwen3-8B",
        split="dev",
        model_temp=0.0,
        embedder_name=embedder,
        reranker_name=None,
        retrieval_conf=RetrievalConfig(unit="passage", method=method, k=k),
        max_context_tokens=1800,
        prompt_file=prompt_file,
        graph=(
            GraphConfig(kg_path=str(Path(data_dir) / "kg.jsonl"), fuse_with_hybrid=fuse, **graph)
            if method == "graph"
            else None
        ),
    )


def prompts() -> list[str]:
    return [user for _, user in FakeClient.instances[0].calls]


def line(triple: Triple) -> str:
    return verbalize(Fact(triple=triple, hop_n=1))


# --------------------------------------------------------------------------- building


def test_graph_method_builds_a_retrieval_pipeline(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(data_dir, prompt_file), data_dir)
    assert isinstance(pipeline, RetrievalPipeline)


def test_graph_only_retriever_needs_no_embedder(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(data_dir, prompt_file, fuse=False), data_dir)
    assert pipeline.retriever is pipeline.graph_retriever
    assert isinstance(pipeline.graph_retriever, GraphRetriever)
    assert pipeline.embedder is None


def test_fused_retriever_combines_dense_bm25_and_graph(data_dir, prompt_file):
    pytest.importorskip("faiss")
    config = make_config(data_dir, prompt_file, fuse=True, embedder="fake-embedder")
    pipeline = build_pipeline(config, data_dir)
    assert isinstance(pipeline.retriever, HybridRetriever)
    dense, bm25, graph = pipeline.retriever.retrievers
    assert isinstance(dense, DenseRetriever)
    assert isinstance(bm25, BM25Retriever)
    assert graph is pipeline.graph_retriever


def test_fused_retriever_needs_an_embedder(data_dir, prompt_file):
    with pytest.raises(ValueError, match=r"needs models\.embedder"):
        build_pipeline(make_config(data_dir, prompt_file, fuse=True, embedder=None), data_dir)


def test_graph_settings_reach_the_retriever(data_dir, prompt_file):
    config = make_config(data_dir, prompt_file, hops=1, max_neighbors=5, max_triples=7)
    retriever = build_pipeline(config, data_dir).graph_retriever
    assert len(retriever.graph) == len(TRIPLES)
    assert (retriever.hops, retriever.max_neighbors, retriever.max_triples) == (1, 5, 7)
    assert retriever.documents is not None
    assert "p1" in retriever.documents


def test_fact_budget_reaches_the_generator(data_dir, prompt_file):
    config = make_config(data_dir, prompt_file, max_fact_tokens=123)
    assert build_pipeline(config, data_dir).generator.fact_limit == 123


def test_other_methods_have_no_graph(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(data_dir, prompt_file, method="bm25"), data_dir)
    assert pipeline.graph_retriever is None
    assert pipeline.generator.fact_limit is None


# --------------------------------------------------------------------------- running


def test_graph_run_retrieves_the_bridge_passage(data_dir, prompt_file):
    answers = build_pipeline(make_config(data_dir, prompt_file), data_dir).run()
    # p2 (Carpenter's birth date) is never named in q1; the graph reaches it at hop 2
    assert answers[0].retrieved == ["p1", "p2"]


def test_prompt_has_ranked_facts_before_the_passages(data_dir, prompt_file):
    build_pipeline(make_config(data_dir, prompt_file), data_dir).run()
    prompt = prompts()[0]
    facts_block = prompt.split("\n\nContext:\n")[0]
    assert facts_block == "Facts:\n" + "\n".join([line(K1), line(K3), line(K2)])
    assert "[p1] Escape from L.A.\n" in prompt
    assert prompt.endswith(f"Question: {QUESTIONS[0].question}\nAnswer:")


def test_question_without_entities_gets_no_facts(data_dir, prompt_file):
    answers = build_pipeline(make_config(data_dir, prompt_file), data_dir).run()
    assert answers[1].retrieved == []
    assert answers[1].debug.facts == []
    assert prompts()[1] == f"Question: {QUESTIONS[1].question}\nAnswer:"


def test_debug_records_seeds_and_facts(data_dir, prompt_file):
    answers = build_pipeline(make_config(data_dir, prompt_file), data_dir).run()
    assert answers[0].debug.seeds == ["escape from l a"]
    assert answers[0].debug.facts == [line(K1), line(K3), line(K2)]
    assert answers[1].debug.seeds == []


def test_save_debug_writes_seeds_and_facts(data_dir, prompt_file, tmp_path):
    answers = build_pipeline(make_config(data_dir, prompt_file), data_dir).run()
    path = tmp_path / "graph_rag-debug.jsonl"
    Pipeline.save_debug(str(path), answers)
    first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert first["seeds"] == ["escape from l a"]
    assert first["facts"] == [line(K1), line(K3), line(K2)]


def test_fused_run_keeps_text_retrieval_and_adds_the_graph(data_dir, prompt_file):
    pytest.importorskip("faiss")
    config = make_config(data_dir, prompt_file, fuse=True, embedder="fake-embedder", k=3)
    answers = build_pipeline(config, data_dir).run()
    assert {"p1", "p2"} <= set(answers[0].retrieved)
    assert answers[1].retrieved, "dense and BM25 still answer questions the graph cannot link"
    assert answers[0].debug.facts == [line(K1), line(K3), line(K2)]


def test_cited_graph_run_can_cite_a_fact(data_dir, prompt_file, monkeypatch):
    monkeypatch.setattr(
        FakeClient, "response", '{"answer": "1948", "cited": ["p2"], "abstained": false}'
    )
    config = make_config(data_dir, prompt_file, k=1).model_copy(update={"output_format": "cited"})
    answers = build_pipeline(config, data_dir).run()
    # only p1 is retrieved, but the K2 fact carries [p2]
    assert answers[0].retrieved == ["p1"]
    assert answers[0].cited == ["p2"]


# --------------------------------------------------------------------------- gold masking


@pytest.mark.parametrize("fuse", [False, True], ids=["graph_only", "fused"])
def test_masked_graph_run_hides_gold_everywhere(data_dir, prompt_file, fuse):
    if fuse:
        pytest.importorskip("faiss")
    embedder = "fake-embedder" if fuse else None
    config = make_config(data_dir, prompt_file, fuse=fuse, embedder=embedder, k=3)
    answers = build_pipeline(config.model_copy(update={"masking": "gold"}), data_dir).run()
    gold = {label.qid: set(label.gold_doc_ids) for label in LABELS}
    for answer in answers:
        assert not gold[answer.qid] & set(answer.retrieved)
        assert not gold[answer.qid] & set(answer.debug.kept)
        for fact_line in answer.debug.facts:
            assert not any(f"[{doc}]" in fact_line for doc in gold[answer.qid])


def test_unmasked_graph_run_does_show_gold(data_dir, prompt_file):
    # the same run without masking finds the gold facts, so the test above is not vacuous
    answers = build_pipeline(make_config(data_dir, prompt_file), data_dir).run()
    assert answers[0].debug.facts
    assert {"p1", "p2"} <= set(answers[0].retrieved)
