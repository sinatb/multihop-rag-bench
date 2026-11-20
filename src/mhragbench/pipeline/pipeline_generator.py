from mhragbench.pipeline.base import DEFAULT_DATA_DIR, Pipeline
from mhragbench.pipeline.closed_book_pipeline import ClosedBookPipeline
from mhragbench.pipeline.retrieval_pipeline import RetrievalPipeline
from mhragbench.utils.config import LLMConfig, parse_config


def build_pipeline(config: LLMConfig, data_dir: str = DEFAULT_DATA_DIR) -> Pipeline:
    if config.retrieval_conf is None:
        return ClosedBookPipeline(config, data_dir)
    return RetrievalPipeline(config, data_dir)


def run_pipeline(config_path: str):
    config = parse_config(path=config_path)
    pipeline = build_pipeline(config)
    answers = pipeline.run()
    Pipeline.save(answers=answers, path=f"{config.system_name}-result")
    Pipeline.save_debug(answers=answers, path=f"{config.system_name}-debug.jsonl")
