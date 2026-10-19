from pathlib import Path

from tqdm.auto import tqdm

from mhragbench.data.base import Answer, Document, Label, Question
from mhragbench.data.loader import BaseIndex, load_jsonl, write_jsonl
from mhragbench.generator.basic_generator import BasicGenerator
from mhragbench.retriever.dense_retriever import DenseRetriever
from mhragbench.utils.config import LLMConfig

DEFAULT_DATA_DIR = "data/course_pack_v1"


# TODO : The current version of pipeline has hardcoded Retriever, Embedder and Generators, make a factory for it.
class Pipeline:
    def __init__(self, config: LLMConfig, data_dir: str = DEFAULT_DATA_DIR) -> None:
        self.config = config
        if config.model_name is None:
            raise ValueError("Model name can not be null. Change the config")
        oracle = config.retrieval_conf is not None and config.retrieval_conf.is_oracle
        if config.retrieval_conf is not None and not oracle and config.embedder_name is None:
            raise ValueError("settings.retrieval is set but models.embedder is null")

        # Loading the documents and questions
        data = Path(data_dir)
        self.documents_index = BaseIndex(load_jsonl(str(data / "corpus.jsonl"), Document))
        self.questions_index = BaseIndex(
            load_jsonl(str(data / f"questions_{config.split}.jsonl"), Question)
        )

        # Oracle context uses the gold docs as context, so it needs the labels of the split
        self.labels_index: BaseIndex[Label] | None = None
        if oracle:
            labels_path = data / f"labels_{config.split}.jsonl"
            if not labels_path.exists():
                raise ValueError(
                    f"oracle retrieval needs gold labels, but {labels_path} does not exist "
                    "(only the dev split has labels)"
                )
            self.labels_index = BaseIndex(load_jsonl(str(labels_path), Label))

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
        if config.retrieval_conf is not None and not oracle and self.embedder is not None:
            embeddings = [self.embedder.embed_document(doc) for doc in self.documents_index]
            self.retriever = DenseRetriever(
                document_embeddings=embeddings,
                documents=self.documents_index,
                embedder=self.embedder,
            )

    def answer(self, question: Question) -> Answer:
        context: list[Document] = []
        retrieval = self.config.retrieval_conf
        if self.labels_index is not None:
            gold_ids = self.labels_index[question.qid].gold_doc_ids
            context = [self.documents_index[doc_id] for doc_id in gold_ids]
        elif self.retriever is not None and retrieval is not None and retrieval.k is not None:
            context = self.retriever.retrieve(question, retrieval.k)
        return self.generator.generate(question, context)

    def run(self) -> list[Answer]:
        answers: list[Answer] = []
        progress = tqdm(self.questions_index, desc=self.config.system_name, unit="q")
        for question in progress:
            progress.set_postfix(qid=question.qid)
            answer = self.answer(question)
            progress.set_postfix(qid=question.qid, docs=",".join(answer.retrieved) or "-")
            answers.append(answer)
        return answers

    @staticmethod
    def save(path: str, answers: list[Answer]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, answers)
