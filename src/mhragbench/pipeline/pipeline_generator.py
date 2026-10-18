from mhragbench.pipeline.base import PipeLine
from mhragbench.utils.config import parse_config


def run_pipeline(config_path : str):
    config = parse_config(path= config_path)
    pipeline = PipeLine(config=config)
    answers = pipeline.run()
    PipeLine.save(answers=answers, path=f"{config.system_name}-result")