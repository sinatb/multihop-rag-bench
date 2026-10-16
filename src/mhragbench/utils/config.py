import yaml

from mhragbench.generator.base import LLMConfig, RetrievalConfig


def parse_config(path: str) -> LLMConfig:

    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    return LLMConfig(
        model_name=data["models"]["llm"]["name"],
        split=data["split"],
        model_temp=data["models"]["llm"]["temperature"],
        embedder_name=data["models"]["embedder"],
        reranker_name=data["models"]["reranker"],
        retrieval_conf=RetrievalConfig(
            unit=data["settings"]["retrieval"]["unit"], k=data["settings"]["retrieval"]["k"]
        ),
        max_context_tokens=data["settings"]["max_context_tokens"],
        prompt_file=data["settings"]["prompt_file"],
    )
