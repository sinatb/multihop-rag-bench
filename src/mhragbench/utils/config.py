import yaml
from pydantic import BaseModel


class RetrievalConfig(BaseModel):
    unit: str
    k: int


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
            None if retrieval is None else RetrievalConfig(unit=retrieval["unit"], k=retrieval["k"])
        ),
        max_context_tokens=data["settings"]["max_context_tokens"],
        prompt_file=data["settings"]["prompt_file"],
    )
