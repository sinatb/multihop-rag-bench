from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ORACLE_METHOD = "oracle"
GRAPH_METHOD = "graph"


class RetrievalConfig(BaseModel):
    unit: Literal["passage", "sentence"]
    method: Literal["oracle", "dense", "bm25", "hybrid", "graph"]
    k: int | None = None
    include_title: bool = False

    @model_validator(mode="after")
    def k_required_unless_oracle(self) -> "RetrievalConfig":
        if self.method != ORACLE_METHOD and self.k is None:
            raise ValueError(f"settings.retrieval.k is required for method '{self.method}'")
        return self

    @property
    def is_oracle(self) -> bool:
        return self.method == ORACLE_METHOD


class GraphConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kg_path: str
    hops: int = Field(default=2, ge=1)
    max_neighbors: int | None = Field(default=20, ge=1)
    max_triples: int | None = Field(default=60, ge=1)
    max_fact_tokens: int | None = Field(default=600, ge=0)
    fuse_with_hybrid: bool = True


class LLMConfig(BaseModel):
    system_name: str
    model_name: str
    split: str
    model_temp: float
    embedder_name: str | None
    reranker_name: str | None
    retrieval_conf: RetrievalConfig | None
    max_context_tokens: int
    prompt_file: str
    # "cited": the model replies with {"answer", "cited", "abstained"} (prompts/cite_abstain.txt)
    output_format: Literal["plain", "cited"] = "plain"
    max_new_tokens: int = 32
    masking: Literal["gold"] | None = None
    graph: GraphConfig | None = None

    @model_validator(mode="after")
    def masking_needs_real_retrieval(self) -> "LLMConfig":
        if self.masking is not None and (
            self.retrieval_conf is None or self.retrieval_conf.is_oracle
        ):
            raise ValueError(
                "settings.masking needs a dense, bm25, hybrid or graph retrieval method"
            )
        return self

    @model_validator(mode="after")
    def graph_settings_match_method(self) -> "LLMConfig":
        is_graph = self.retrieval_conf is not None and self.retrieval_conf.method == GRAPH_METHOD
        if is_graph and self.graph is None:
            raise ValueError("method 'graph' needs a settings.graph block")
        if not is_graph and self.graph is not None:
            raise ValueError("settings.graph is only used by method 'graph'")
        if is_graph and self.retrieval_conf.unit != "passage":
            raise ValueError(
                "method 'graph' returns passages, so settings.retrieval.unit must be 'passage'"
            )
        return self


def parse_config(path: str) -> LLMConfig:

    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    retrieval = data["settings"]["retrieval"]
    graph = data["settings"].get("graph")
    return LLMConfig(
        system_name=data["system_name"],
        model_name=data["models"]["llm"]["name"],
        split=data["split"],
        model_temp=data["models"]["llm"]["temperature"],
        embedder_name=data["models"]["embedder"],
        reranker_name=data["models"]["reranker"],
        retrieval_conf=(
            None
            if retrieval is None
            else RetrievalConfig(
                unit=retrieval["unit"],
                method=retrieval.get("method"),
                k=retrieval.get("k"),
                include_title=retrieval.get("include_title", False),
            )
        ),
        max_context_tokens=data["settings"]["max_context_tokens"],
        prompt_file=data["settings"]["prompt_file"],
        output_format=data["settings"].get("output_format", "plain"),
        max_new_tokens=data["settings"].get("max_new_tokens", 32),
        masking=data["settings"].get("masking"),
        graph=None if graph is None else GraphConfig(**graph),
    )


class ExtractionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_name: str
    model_name: str
    subset_file: str
    corpus_file: str
    prompt_file: str
    max_new_tokens: int = Field(default=512, ge=1)


def parse_extraction_config(path: str) -> ExtractionConfig:
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)
    settings = data["settings"]
    return ExtractionConfig(
        system_name=data["system_name"],
        model_name=data["models"]["llm"]["name"],
        subset_file=settings["subset_file"],
        corpus_file=settings["corpus_file"],
        prompt_file=settings["prompt_file"],
        max_new_tokens=settings.get("max_new_tokens", 512),
    )
