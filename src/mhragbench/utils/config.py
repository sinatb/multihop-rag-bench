import yaml
from pydantic import BaseModel, model_validator

ORACLE_UNIT = "oracle"


class RetrievalConfig(BaseModel):
    unit: str
    k: int | None = None

    @model_validator(mode="after")
    def k_required_unless_oracle(self) -> "RetrievalConfig":
        if self.unit != ORACLE_UNIT and self.k is None:
            raise ValueError(f"settings.retrieval.k is required for unit '{self.unit}'")
        return self

    @property
    def is_oracle(self) -> bool:
        return self.unit == ORACLE_UNIT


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
            else RetrievalConfig(unit=retrieval["unit"], k=retrieval.get("k"))
        ),
        max_context_tokens=data["settings"]["max_context_tokens"],
        prompt_file=data["settings"]["prompt_file"],
    )
