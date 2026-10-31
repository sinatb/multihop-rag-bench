from abc import ABC, abstractmethod
from pathlib import Path

from mhragbench.data.base import Answer, Document, Question
from mhragbench.data.loader import BaseIndex, load_jsonl, write_jsonl
from mhragbench.generator.basic_generator import BasicGenerator
from mhragbench.utils.config import LLMConfig

DEFAULT_DATA_DIR = "data/course_pack_v1"


class Pipeline(ABC):
    def __init__(self, config: LLMConfig, data_dir: str = DEFAULT_DATA_DIR) -> None:
        self.config = config
        if config.model_name is None:
            raise ValueError("Model name can not be null. Change the config")

        # Loading the documents and questions
        data = Path(data_dir)
        self.documents_index = BaseIndex(load_jsonl(str(data / "corpus.jsonl"), Document))
        self.questions_index = BaseIndex(
            load_jsonl(str(data / f"questions_{config.split}.jsonl"), Question)
        )

        system_prompt = Path(config.prompt_file).read_text(encoding="utf-8").strip()
        # Note that client is not provided to Generator because we want a simple transformer client in kaggle
        self.generator = BasicGenerator(config.model_name, system_prompt)

        # Create the embedder and retriever, Implementation details is left to concrete pipelines.
        self.embedder = None
        self.retriever = None

    @abstractmethod
    def answer(self, question: Question) -> Answer:
        pass

    @abstractmethod
    def run(self) -> list[Answer]:
        pass

    @staticmethod
    def save(path: str, answers: list[Answer]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, answers)
