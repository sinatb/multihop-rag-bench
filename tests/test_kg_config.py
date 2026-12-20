"""Tests for the phase 3 config: `method: graph` and the `settings.graph` block.

These tests are written before the code (TDD). They pin down this API in utils/config.py:

    class GraphConfig(BaseModel):          # unknown keys are an error (extra="forbid")
        kg_path: str                       # required, e.g. data/course_pack_v1/silver_kg.jsonl
        hops: int = 2                      # >= 1
        max_neighbors: int | None = 20     # >= 1, None = no cap
        max_triples: int | None = 60       # >= 1, None = no cap
        max_fact_tokens: int | None = 600  # >= 0, tokens the facts may add to the prompt
        fuse_with_hybrid: bool = True      # fuse graph + dense + BM25 with RRF, or graph alone

    RetrievalConfig.method also accepts "graph"
    LLMConfig.graph: GraphConfig | None = None

Rules:
- `method: graph` needs a `settings.graph` block, and a `settings.graph` block needs
  `method: graph` (it would otherwise be ignored without a word).
- `method: graph` needs `unit: passage`: the graph returns passages, not sentences.
- Gold masking works with `method: graph`.
- `parse_config` reads `settings.graph`, and configs without it (phases 1-2) get `None`.
- The shipped `configs/graph_rag.yml` is the phase 3 system. To compare it fairly with
  `hybrid_rag.yml`, it keeps the same model, embedder, k, token budget and reply format.
"""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from mhragbench.utils.config import GraphConfig, LLMConfig, RetrievalConfig, parse_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
KG_PATH = "data/course_pack_v1/silver_kg.jsonl"


def config_dict(retrieval: dict | None, graph: dict | None = None) -> dict:
    settings = {
        "retrieval": retrieval,
        "max_context_tokens": 1800,
        "prompt_file": "prompts/cite_abstain.txt",
        "output_format": "cited",
        "max_new_tokens": 128,
        "masking": None,
    }
    if graph is not None:
        settings["graph"] = graph
    return {
        "system_name": "graph_rag",
        "phase": 3,
        "split": "dev",
        "models": {
            "llm": {"name": "Qwen/Qwen3-8B", "temperature": 0},
            "embedder": "BAAI/bge-small-en-v1.5",
            "reranker": None,
        },
        "settings": settings,
    }


def write_config(tmp_path: Path, data: dict) -> str:
    path = tmp_path / "run_config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


def llm_config(retrieval: RetrievalConfig | None, graph: GraphConfig | None, **extra) -> LLMConfig:
    return LLMConfig(
        system_name="graph_rag",
        model_name="Qwen/Qwen3-8B",
        split="dev",
        model_temp=0.0,
        embedder_name="BAAI/bge-small-en-v1.5",
        reranker_name=None,
        retrieval_conf=retrieval,
        max_context_tokens=1800,
        prompt_file="prompts/cite_abstain.txt",
        graph=graph,
        **extra,
    )


GRAPH_RETRIEVAL = RetrievalConfig(unit="passage", method="graph", k=10)


# --------------------------------------------------------------------------- GraphConfig


def test_graph_config_defaults() -> None:
    graph = GraphConfig(kg_path=KG_PATH)
    assert graph.hops == 2
    assert graph.max_neighbors == 20
    assert graph.max_triples == 60
    assert graph.max_fact_tokens == 600
    assert graph.fuse_with_hybrid is True


def test_graph_config_needs_kg_path() -> None:
    with pytest.raises(ValidationError):
        GraphConfig()


def test_graph_config_rejects_unknown_keys() -> None:
    # a typo must not be silently ignored
    with pytest.raises(ValidationError):
        GraphConfig(kg_path=KG_PATH, max_neighbours=5)


@pytest.mark.parametrize(
    "bad",
    [{"hops": 0}, {"max_neighbors": 0}, {"max_triples": 0}, {"max_fact_tokens": -1}],
)
def test_graph_config_rejects_out_of_range_values(bad: dict) -> None:
    with pytest.raises(ValidationError):
        GraphConfig(kg_path=KG_PATH, **bad)


def test_graph_config_caps_can_be_turned_off() -> None:
    graph = GraphConfig(kg_path=KG_PATH, max_neighbors=None, max_triples=None, max_fact_tokens=None)
    assert graph.max_neighbors is None
    assert graph.max_triples is None
    assert graph.max_fact_tokens is None


# --------------------------------------------------------------------------- LLMConfig


def test_retrieval_method_accepts_graph() -> None:
    assert GRAPH_RETRIEVAL.method == "graph"
    assert not GRAPH_RETRIEVAL.is_oracle


def test_graph_method_with_graph_settings() -> None:
    config = llm_config(GRAPH_RETRIEVAL, GraphConfig(kg_path=KG_PATH))
    assert config.graph.kg_path == KG_PATH


def test_graph_method_needs_graph_settings() -> None:
    with pytest.raises(ValidationError, match=r"settings\.graph"):
        llm_config(GRAPH_RETRIEVAL, None)


@pytest.mark.parametrize(
    "retrieval",
    [None, RetrievalConfig(unit="passage", method="hybrid", k=10)],
    ids=["closed_book", "hybrid"],
)
def test_graph_settings_need_graph_method(retrieval: RetrievalConfig | None) -> None:
    with pytest.raises(ValidationError, match=r"settings\.graph"):
        llm_config(retrieval, GraphConfig(kg_path=KG_PATH))


def test_graph_method_needs_passage_unit() -> None:
    sentences = RetrievalConfig(unit="sentence", method="graph", k=10)
    with pytest.raises(ValidationError, match="passage"):
        llm_config(sentences, GraphConfig(kg_path=KG_PATH))


def test_graph_method_allows_gold_masking() -> None:
    config = llm_config(GRAPH_RETRIEVAL, GraphConfig(kg_path=KG_PATH), masking="gold")
    assert config.masking == "gold"


def test_other_methods_have_no_graph_by_default() -> None:
    config = llm_config(RetrievalConfig(unit="passage", method="hybrid", k=10), None)
    assert config.graph is None


# --------------------------------------------------------------------------- parse_config


def test_parse_config_reads_graph_settings(tmp_path: Path) -> None:
    graph = {
        "kg_path": KG_PATH,
        "hops": 1,
        "max_neighbors": 5,
        "max_triples": 30,
        "max_fact_tokens": 400,
        "fuse_with_hybrid": False,
    }
    retrieval = {"unit": "passage", "method": "graph", "k": 10}
    config = parse_config(write_config(tmp_path, config_dict(retrieval, graph)))
    assert config.retrieval_conf.method == "graph"
    assert config.graph == GraphConfig(**graph)


def test_parse_config_fills_graph_defaults(tmp_path: Path) -> None:
    retrieval = {"unit": "passage", "method": "graph", "k": 10}
    config = parse_config(write_config(tmp_path, config_dict(retrieval, {"kg_path": KG_PATH})))
    assert config.graph == GraphConfig(kg_path=KG_PATH)


def test_parse_config_without_graph_block(tmp_path: Path) -> None:
    retrieval = {"unit": "passage", "method": "hybrid", "k": 10}
    assert parse_config(write_config(tmp_path, config_dict(retrieval))).graph is None


def test_parse_config_rejects_a_typo_in_the_graph_block(tmp_path: Path) -> None:
    retrieval = {"unit": "passage", "method": "graph", "k": 10}
    data = config_dict(retrieval, {"kg_path": KG_PATH, "hop": 1})
    with pytest.raises(ValidationError):
        parse_config(write_config(tmp_path, data))


@pytest.mark.parametrize("name", ["hybrid_rag", "dense_rag", "closed_book"])
def test_earlier_shipped_configs_have_no_graph(name: str) -> None:
    assert parse_config(str(CONFIG_DIR / f"{name}.yml")).graph is None


# --------------------------------------------------------------------------- configs/graph_rag.yml


@pytest.fixture
def graph_rag() -> LLMConfig:
    return parse_config(str(CONFIG_DIR / "graph_rag.yml"))


def test_graph_rag_config_is_the_phase_3_system(graph_rag: LLMConfig) -> None:
    raw = yaml.safe_load((CONFIG_DIR / "graph_rag.yml").read_text(encoding="utf-8"))
    assert raw["phase"] == 3
    assert graph_rag.system_name == "graph_rag"
    assert graph_rag.retrieval_conf.method == "graph"
    assert graph_rag.graph.kg_path == KG_PATH
    assert graph_rag.graph.fuse_with_hybrid is True
    assert graph_rag.masking is None


def test_graph_rag_is_a_fair_comparison_with_hybrid_rag(graph_rag: LLMConfig) -> None:
    hybrid = parse_config(str(CONFIG_DIR / "hybrid_rag.yml"))
    for field in (
        "model_name",
        "model_temp",
        "embedder_name",
        "max_context_tokens",
        "max_new_tokens",
        "output_format",
        "split",
    ):
        assert getattr(graph_rag, field) == getattr(hybrid, field), field
    assert graph_rag.retrieval_conf.k == hybrid.retrieval_conf.k
    assert graph_rag.retrieval_conf.unit == hybrid.retrieval_conf.unit


def test_graph_rag_prompt_explains_the_facts(graph_rag: LLMConfig) -> None:
    prompt = (REPO_ROOT / graph_rag.prompt_file).read_text(encoding="utf-8")
    assert graph_rag.prompt_file != "prompts/cite_abstain.txt"
    assert "Facts" in prompt
