from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

ORACLE_METHOD = "oracle"


class RetrievalConfig(BaseModel):
    # sentence: retrieve sentences, rank passages by their best sentence (max-pooling)
    unit: Literal["passage", "sentence"]
    method: Literal["oracle", "dense", "bm25", "hybrid"]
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

    @model_validator(mode="after")
    def masking_needs_real_retrieval(self) -> "LLMConfig":
        if self.masking is not None and (
            self.retrieval_conf is None or self.retrieval_conf.is_oracle
        ):
            raise ValueError("settings.masking needs a dense, bm25 or hybrid retrieval method")
        return self


def parse_config(path: str) -> LLMConfig:

    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    retrieval = data["settings"]["retrieval"]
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
    )
