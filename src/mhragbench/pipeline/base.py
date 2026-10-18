from pathlib import Path

from mhragbench.data.loader import BaseIndex, load_jsonl, write_jsonl
from mhragbench.data.schema import Answer, Document, Question
from mhragbench.generator.basic_generator import BasicGenerator
from mhragbench.retriever.dense_retriever import DenseRetriever
from mhragbench.utils.config import LLMConfig

DEFAULT_DATA_DIR = "data/course_pack_v1"


class PipeLine:
    def __init__(self, config: LLMConfig, data_dir: str = DEFAULT_DATA_DIR) -> None:
        self.config = config
        if config.model_name is None:
            raise ValueError("Model name can not be null. Change the config")
        if config.retrieval_conf is not None and config.embedder_name is None:
            raise ValueError("settings.retrieval is set but models.embedder is null")

        # Loading the documents and questions
        data = Path(data_dir)
        self.documents_index = BaseIndex(load_jsonl(str(data / "corpus.jsonl"), Document))
        self.questions_index = BaseIndex(
            load_jsonl(str(data / f"questions_{config.split}.jsonl"), Question)
        )

        system_prompt = Path(config.prompt_file).read_text(encoding="utf-8").strip()
        # Note that client is not provided to Generator because we want a simple transformer client in kaggle
        self.generator = BasicGenerator(config.model_name, system_prompt)

        # Loading the embedder and retriever and calculating the embeddings
        self.embedder = None
        self.retriever = None
        if config.embedder_name is not None:
            # imported lazily so a closed-book pipeline does not need sentence_transformers
            from mhragbench.embedder.simple_embedder import SimpleEmbedder

            self.embedder = SimpleEmbedder(config.embedder_name)
        if config.retrieval_conf is not None and self.embedder is not None:
            embeddings = [self.embedder.embed_document(doc) for doc in self.documents_index]
            self.retriever = DenseRetriever(
                document_embeddings=embeddings,
                documents=self.documents_index,
                embedder=self.embedder,
            )

    def answer(self, question: Question) -> Answer:
        context: list[Document] = []
        if self.retriever is not None and self.config.retrieval_conf is not None:
            context = self.retriever.retrieve(question, self.config.retrieval_conf.k)
        return self.generator.generate(question, context)

    def run(self) -> list[Answer]:
        return [self.answer(question) for question in self.questions_index]

    @staticmethod
    def save(path: str, answers: list[Answer]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, answers)
