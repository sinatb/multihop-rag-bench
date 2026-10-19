from mhragbench.pipeline.base import Pipeline
from mhragbench.utils.config import parse_config


def run_pipeline(config_path: str):
    config = parse_config(path=config_path)
    pipeline = Pipeline(config=config)
    answers = pipeline.run()
    Pipeline.save(answers=answers, path=f"{config.system_name}-result")
