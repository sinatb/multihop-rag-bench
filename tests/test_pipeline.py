"""Tests for the pipelines and build_pipeline.

The LLM client and sentence-transformers are replaced by fake modules, and the pipeline reads a
tiny course pack written to a temp dir, so nothing here needs torch or a model.
"""

import json
import re
import sys
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import yaml

from mhragbench.data.base import Answer, Document, Label, Question
from mhragbench.data.loader import BaseIndex, load_jsonl, write_jsonl
from mhragbench.pipeline.base import Pipeline
from mhragbench.pipeline.closed_book_pipeline import ClosedBookPipeline
from mhragbench.pipeline.pipeline_generator import build_pipeline
from mhragbench.pipeline.retrieval_pipeline import RetrievalPipeline
from mhragbench.retriever.bm25_retriever import BM25Retriever
from mhragbench.retriever.dense_retriever import DenseRetriever
from mhragbench.retriever.fusion import HybridRetriever
from mhragbench.retriever.oracle_retriever import OracleRetriever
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


def without_debug(answer: Answer) -> Answer:
    """Answer compares its debug info too, which a hand-built or loaded Answer lacks."""
    return answer.model_copy(update={"debug": None})


class FakeClient:
    instances: ClassVar[list["FakeClient"]] = []

    response = "Answer: sina"

    def __init__(self, model: str, max_tokens: int = 32) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.calls: list[tuple[str, str]] = []
        FakeClient.instances.append(self)

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.response

    def count_tokens(self, text: str) -> int:
        # whitespace words stand in for the LLM tokenizer
        return len(text.split())


class FakeSentenceTransformer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.encoded: list[str] = []

    def encode(self, text: str | list[str], **kwargs) -> np.ndarray:
        if isinstance(text, list):
            return np.stack([self.encode(t, **kwargs) for t in text])
        self.encoded.append(text)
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


def make_config(
    prompt_file: str, embedder: str | None = None, k: int | None = None, method: str = "dense"
) -> LLMConfig:
    """No k means closed book (retrieval: null)."""
    return LLMConfig(
        system_name="closed_book",
        model_name="Qwen/Qwen3-8B",
        split="dev",
        model_temp=0.0,
        embedder_name=embedder,
        reranker_name=None,
        retrieval_conf=(None if k is None else RetrievalConfig(unit="passage", method=method, k=k)),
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


def test_pipeline_passes_context_budget_to_generator(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(prompt_file), data_dir)
    assert pipeline.generator.context_limit == 1800


def test_pipeline_loads_corpus_and_split(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(prompt_file), data_dir)
    assert pipeline.documents_index.item_ids == ["p1", "p2", "p3"]
    assert pipeline.questions_index.item_ids == ["q1", "q2"]


def test_build_pipeline_without_retrieval_is_closed_book(data_dir, prompt_file):
    assert isinstance(build_pipeline(make_config(prompt_file), data_dir), ClosedBookPipeline)


def test_build_pipeline_sends_oracle_through_retrieval_pipeline(data_dir, prompt_file):
    write_jsonl(str(Path(data_dir) / "labels_dev.jsonl"), LABELS)
    pipeline = build_pipeline(make_oracle_config(prompt_file), data_dir)
    assert isinstance(pipeline, RetrievalPipeline)
    assert isinstance(pipeline.retriever, OracleRetriever)


def test_build_pipeline_picks_dense(data_dir, prompt_file):
    pytest.importorskip("faiss")
    pipeline = build_pipeline(make_config(prompt_file, embedder="fake-embedder", k=2), data_dir)
    assert isinstance(pipeline, RetrievalPipeline)
    assert isinstance(pipeline.retriever, DenseRetriever)
    assert pipeline.embedder is not None


def test_build_pipeline_picks_bm25_without_an_embedder(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(prompt_file, k=2, method="bm25"), data_dir)
    assert isinstance(pipeline, RetrievalPipeline)
    assert isinstance(pipeline.retriever, BM25Retriever)
    assert pipeline.embedder is None


def test_build_pipeline_picks_hybrid(data_dir, prompt_file):
    pytest.importorskip("faiss")
    config = make_config(prompt_file, embedder="fake-embedder", k=2, method="hybrid")
    pipeline = build_pipeline(config, data_dir)
    assert isinstance(pipeline.retriever, HybridRetriever)
    assert [type(r) for r in pipeline.retriever.retrievers] == [DenseRetriever, BM25Retriever]


def test_pipeline_is_abstract(data_dir, prompt_file):
    with pytest.raises(TypeError):
        Pipeline(make_config(prompt_file), data_dir)


@pytest.mark.parametrize("method", ["dense", "hybrid"])
def test_embedding_methods_without_embedder_raise(data_dir, prompt_file, method):
    with pytest.raises(ValueError, match=r"models\.embedder"):
        build_pipeline(make_config(prompt_file, k=2, method=method), data_dir)


def test_retrieval_pipeline_without_retrieval_settings_raises(data_dir, prompt_file):
    with pytest.raises(ValueError, match=re.escape("settings.retrieval")):
        RetrievalPipeline(make_config(prompt_file), data_dir)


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
    assert [without_debug(a) for a in answers] == [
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


def test_bm25_run_retrieves_by_keyword(data_dir, prompt_file):
    answers = build_pipeline(make_config(prompt_file, k=1, method="bm25"), data_dir).run()
    assert [a.retrieved for a in answers] == [["p1"], ["p2"]]


def test_hybrid_run_retrieves_top_k(data_dir, prompt_file):
    pytest.importorskip("faiss")
    config = make_config(prompt_file, embedder="fake-embedder", k=2, method="hybrid")
    answers = build_pipeline(config, data_dir).run()
    assert [a.retrieved[0] for a in answers] == ["p1", "p2"]
    assert all(len(a.retrieved) == 2 for a in answers)


def test_save_writes_answers_as_jsonl(data_dir, prompt_file, tmp_path):
    answers = build_pipeline(make_config(prompt_file), data_dir).run()
    path = tmp_path / "runs" / "closed_book" / "predictions.jsonl"
    Pipeline.save(str(path), answers)
    assert load_jsonl(str(path), Answer) == [without_debug(a) for a in answers]


def test_save_debug_writes_one_line_per_answer(data_dir, prompt_file, tmp_path):
    answers = build_pipeline(make_config(prompt_file), data_dir).run()
    path = tmp_path / "closed_book-debug.jsonl"
    Pipeline.save_debug(str(path), answers)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["qid"] for line in lines] == ["q1", "q2"]
    assert lines[0] == {
        "qid": "q1",
        "kept": [],
        "n_tokens": answers[0].debug.n_tokens,
        "raw_response": "Answer: sina",
        "parse_ok": None,
        "invalid_cited": [],
        "facts": [],
        "seeds": [],
    }


# --------------------------------------------------------------------------- oracle


def make_oracle_config(prompt_file: str) -> LLMConfig:
    return make_config(prompt_file).model_copy(
        update={
            "system_name": "oracle_context",
            "retrieval_conf": RetrievalConfig(unit="passage", method="oracle"),
        }
    )


def test_oracle_run_uses_gold_docs_as_context(data_dir, prompt_file):
    write_jsonl(str(Path(data_dir) / "labels_dev.jsonl"), LABELS)
    pipeline = build_pipeline(make_oracle_config(prompt_file), data_dir)
    assert pipeline.embedder is None
    assert pipeline.k is None
    answers = pipeline.run()
    assert [a.retrieved for a in answers] == [["p1", "p3"], ["p2"]]
    assert "[p3] Cat" in FakeClient.instances[0].calls[0][1]


def test_plain_output_has_no_citation_fields(data_dir, prompt_file):
    write_jsonl(str(Path(data_dir) / "labels_dev.jsonl"), LABELS)
    answers = build_pipeline(make_oracle_config(prompt_file), data_dir).run()
    assert all(a.cited is None and a.abstained is None for a in answers)


def test_cited_output_passes_settings_and_fills_citation_fields(data_dir, prompt_file, monkeypatch):
    write_jsonl(str(Path(data_dir) / "labels_dev.jsonl"), LABELS)
    reply = '{"answer": "sina", "cited": ["p1", "p2", "p9"], "abstained": false}'
    monkeypatch.setattr(FakeClient, "response", reply)
    config = make_oracle_config(prompt_file).model_copy(
        update={"output_format": "cited", "max_new_tokens": 128}
    )
    pipeline = build_pipeline(config, data_dir)
    assert pipeline.generator.cite
    assert FakeClient.instances[0].max_tokens == 128

    q1, q2 = pipeline.run()
    # q1's context is its gold docs p1, p3: p2 and p9 were not shown, so they are dropped
    assert (q1.answer, q1.cited, q1.abstained) == ("sina", ["p1"], False)
    # q2's context is p2 only
    assert (q2.answer, q2.cited, q2.abstained) == ("sina", ["p2"], False)


def test_oracle_without_labels_raises(data_dir, prompt_file):
    with pytest.raises(ValueError, match="gold labels"):
        build_pipeline(make_oracle_config(prompt_file), data_dir)


@pytest.fixture
def oracle_retriever() -> OracleRetriever:
    return OracleRetriever(documents=BaseIndex(DOCUMENTS), labels_index=BaseIndex(LABELS))


def test_oracle_retriever_returns_all_gold_docs_in_label_order(oracle_retriever):
    assert oracle_retriever.search(QUESTIONS[0]) == [("p1", 1.0), ("p3", 1.0)]
    assert [d.doc_id for d in oracle_retriever.retrieve(QUESTIONS[0])] == ["p1", "p3"]


def test_oracle_retriever_honours_k_and_exclude(oracle_retriever):
    assert oracle_retriever.search(QUESTIONS[0], k=1) == [("p1", 1.0)]
    assert oracle_retriever.search(QUESTIONS[0], exclude={"p1"}) == [("p3", 1.0)]
    assert oracle_retriever.search(QUESTIONS[1], exclude={"p2"}) == []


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


CONFIG_DIR = Path(__file__).parents[1] / "configs"


# kg_extraction.yml is not a QA run; tests/test_kg_extraction_run.py checks it
QA_CONFIGS = sorted(p for p in CONFIG_DIR.glob("*.yml") if p.stem != "kg_extraction")


@pytest.mark.parametrize("path", QA_CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_parse(path):
    config = parse_config(str(path))
    assert config.system_name == path.stem
    assert Path(Path(__file__).parents[1] / config.prompt_file).exists()


@pytest.mark.parametrize(
    "path",
    sorted(p for p in CONFIG_DIR.glob("*.yml") if "phase: 2" in p.read_text()),
    ids=lambda p: p.stem,
)
def test_phase_2_configs_share_the_fair_comparison_settings(path):
    # the hybrid vs dense comparison is only fair if budget, prompt, k and model match
    config = parse_config(str(path))
    assert config.output_format == "cited"
    assert config.prompt_file == "prompts/cite_abstain.txt"
    assert config.max_context_tokens == 1800
    assert config.max_new_tokens == 128
    assert config.retrieval_conf.k == 10
    assert config.embedder_name == "BAAI/bge-small-en-v1.5"
    assert config.split == "dev"


# --------------------------------------------------------------------------- gold masking


def make_masked_config(prompt_file: str, method: str) -> LLMConfig:
    embedder = None if method == "bm25" else "fake-embedder"
    return make_config(prompt_file, embedder=embedder, k=2, method=method).model_copy(
        update={"masking": "gold"}
    )


@pytest.mark.parametrize("method", ["dense", "bm25", "hybrid"])
def test_masked_run_never_retrieves_or_shows_gold(data_dir, prompt_file, method):
    if method != "bm25":
        pytest.importorskip("faiss")
    write_jsonl(str(Path(data_dir) / "labels_dev.jsonl"), LABELS)
    answers = build_pipeline(make_masked_config(prompt_file, method), data_dir).run()
    gold = {label.qid: set(label.gold_doc_ids) for label in LABELS}
    for answer in answers:
        assert answer.retrieved, "masking only removes gold, other passages remain"
        assert not gold[answer.qid] & set(answer.retrieved)
        assert not gold[answer.qid] & set(answer.debug.kept)


def test_unmasked_run_does_retrieve_gold(data_dir, prompt_file):
    # the same question without masking finds its gold passage, so the test above is not vacuous
    answers = build_pipeline(make_config(prompt_file, k=2, method="bm25"), data_dir).run()
    assert "p1" in answers[0].retrieved


def test_masking_without_labels_raises(data_dir, prompt_file):
    with pytest.raises(ValueError, match="gold masking needs gold labels"):
        build_pipeline(make_masked_config(prompt_file, "bm25"), data_dir)


@pytest.mark.parametrize("retrieval", [None, RetrievalConfig(unit="passage", method="oracle")])
def test_masking_needs_a_real_retriever(prompt_file, retrieval):
    fields = make_config(prompt_file).model_dump() | {
        "retrieval_conf": retrieval,
        "masking": "gold",
    }
    with pytest.raises(ValueError, match="masking needs"):
        LLMConfig(**fields)


def test_masking_is_off_by_default(data_dir, prompt_file):
    pipeline = build_pipeline(make_config(prompt_file, k=2, method="bm25"), data_dir)
    assert pipeline.masked_labels is None


# --------------------------------------------------------------------------- title in embeddings


@pytest.mark.parametrize(
    ("include_title", "expected"),
    [(False, "sina is a good boy"), (True, "Sina: sina is a good boy")],
)
def test_dense_embeds_title_only_when_asked(data_dir, prompt_file, include_title, expected):
    pytest.importorskip("faiss")
    config = make_config(prompt_file, embedder="fake-embedder", k=2)
    config = config.model_copy(
        update={
            "retrieval_conf": config.retrieval_conf.model_copy(
                update={"include_title": include_title}
            )
        }
    )
    pipeline = build_pipeline(config, data_dir)
    assert pipeline.embedder.model.encoded[0] == expected


def test_parse_config_reads_masking_and_include_title(tmp_path, prompt_file):
    path = tmp_path / "masked.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "system_name": "hybrid_goldmask",
                "split": "dev",
                "models": {
                    "llm": {"name": "Qwen/Qwen3-8B", "temperature": 0},
                    "embedder": "fake-embedder",
                    "reranker": None,
                },
                "settings": {
                    "retrieval": {
                        "unit": "passage",
                        "method": "hybrid",
                        "k": 10,
                        "include_title": True,
                    },
                    "max_context_tokens": 1800,
                    "prompt_file": prompt_file,
                    "masking": "gold",
                },
            }
        ),
        encoding="utf-8",
    )
    config = parse_config(str(path))
    assert config.masking == "gold"
    assert config.retrieval_conf.include_title is True


@pytest.mark.parametrize("name", ["closed_book", "oracle_context", "dense_rag"])
def test_shipped_configs_have_no_masking_or_title(name):
    config = parse_config(str(Path(__file__).parents[1] / "configs" / f"{name}.yml"))
    assert config.masking is None
    assert config.retrieval_conf is None or config.retrieval_conf.include_title is False


# --------------------------------------------------------------------------- sentence units


SENTENCE_DOCUMENTS = [
    Document(
        doc_id="p1",
        title="Sina",
        text="sina lives here. sina is a good boy",
        sentences=["sina lives here.", "sina is a good boy"],
    ),
    Document(
        doc_id="p2", title="Boat", text="a boat is not a boy", sentences=["a boat is not a boy"]
    ),
    Document(
        doc_id="p3",
        title="Cat",
        text="a cat is a cat. the cat is good",
        sentences=["a cat is a cat.", "the cat is good"],
    ),
]


@pytest.fixture
def sentence_data_dir(tmp_path: Path) -> str:
    write_jsonl(str(tmp_path / "corpus.jsonl"), SENTENCE_DOCUMENTS)
    write_jsonl(str(tmp_path / "questions_dev.jsonl"), QUESTIONS)
    write_jsonl(str(tmp_path / "labels_dev.jsonl"), LABELS)
    return str(tmp_path)


def make_sentence_config(prompt_file: str, method: str, k: int = 3) -> LLMConfig:
    embedder = None if method == "bm25" else "fake-embedder"
    config = make_config(prompt_file, embedder=embedder, k=k, method=method)
    return config.model_copy(
        update={"retrieval_conf": config.retrieval_conf.model_copy(update={"unit": "sentence"})}
    )


@pytest.mark.parametrize("method", ["dense", "bm25", "hybrid"])
def test_sentence_unit_retrieves_passage_ids(sentence_data_dir, prompt_file, method):
    if method != "bm25":
        pytest.importorskip("faiss")
    pipeline = build_pipeline(make_sentence_config(prompt_file, method), sentence_data_dir)
    assert pipeline.units.item_ids == ["p1#0", "p1#1", "p2#0", "p3#0", "p3#1"]
    answers = pipeline.run()
    for answer in answers:
        assert set(answer.retrieved) <= {"p1", "p2", "p3"}
        assert len(answer.retrieved) == len(set(answer.retrieved))
    assert answers[0].retrieved[0] == "p1"
    # the model sees whole passages, not single sentences
    assert "sina lives here. sina is a good boy" in FakeClient.instances[0].calls[0][1]


def test_dense_sentence_unit_embeds_sentences_with_title(sentence_data_dir, prompt_file):
    pytest.importorskip("faiss")
    config = make_sentence_config(prompt_file, "dense")
    config = config.model_copy(
        update={"retrieval_conf": config.retrieval_conf.model_copy(update={"include_title": True})}
    )
    pipeline = build_pipeline(config, sentence_data_dir)
    assert pipeline.embedder.model.encoded[:2] == [
        "Sina: sina lives here.",
        "Sina: sina is a good boy",
    ]


def test_passage_unit_has_no_sentence_index(sentence_data_dir, prompt_file):
    pipeline = build_pipeline(make_config(prompt_file, k=2, method="bm25"), sentence_data_dir)
    assert pipeline.units is None


@pytest.mark.parametrize("method", ["dense", "bm25", "hybrid"])
def test_masking_with_sentence_units_hides_every_gold_sentence(
    sentence_data_dir, prompt_file, method
):
    if method != "bm25":
        pytest.importorskip("faiss")
    config = make_sentence_config(prompt_file, method).model_copy(update={"masking": "gold"})
    answers = build_pipeline(config, sentence_data_dir).run()
    gold = {label.qid: set(label.gold_doc_ids) for label in LABELS}
    for answer in answers:
        assert not gold[answer.qid] & set(answer.retrieved)


def test_retrieval_unit_is_checked():
    with pytest.raises(ValueError):
        RetrievalConfig(unit="paragraph", method="bm25", k=5)
