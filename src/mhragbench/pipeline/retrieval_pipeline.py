from pathlib import Path

from mhragbench.data.base import Answer, Label, Question
from mhragbench.data.loader import BaseIndex, load_jsonl
from mhragbench.embedder.simple_embedder import SimpleEmbedder
from mhragbench.pipeline.base import DEFAULT_DATA_DIR, Pipeline
from mhragbench.retriever.bm25_retriever import BM25Retriever
from mhragbench.retriever.dense_retriever import DenseRetriever
from mhragbench.retriever.fusion import HybridRetriever
from mhragbench.retriever.oracle_retriever import OracleRetriever
from mhragbench.utils.config import LLMConfig

EMBEDDER_METHODS = ("dense", "hybrid")


class RetrievalPipeline(Pipeline):
    def __init__(self, config: LLMConfig, data_dir: str = DEFAULT_DATA_DIR) -> None:
        conf = config.retrieval_conf
        if conf is None:
            raise ValueError("RetrievalPipeline needs settings.retrieval")
        if conf.method in EMBEDDER_METHODS and config.embedder_name is None:
            raise ValueError(f"method '{conf.method}' needs models.embedder, but it is null")
        super().__init__(config, data_dir)
        # None for oracle, which returns every gold doc.
        self.k = conf.k

        match conf.method:
            case "dense":
                self.retriever = self._dense(config.embedder_name)
            case "bm25":
                self.retriever = BM25Retriever(self.documents_index)
            case "hybrid":
                self.retriever = HybridRetriever(
                    [self._dense(config.embedder_name), BM25Retriever(self.documents_index)],
                    self.documents_index,
                )
            case "oracle":
                self.retriever = self._oracle(Path(data_dir) / f"labels_{config.split}.jsonl")
            case _:
                raise ValueError(f"RetrievalPipeline does not handle method '{conf.method}'")

    def _dense(self, embedder_name: str) -> DenseRetriever:
        self.embedder = SimpleEmbedder(embedder_name)
        embeddings = [self.embedder.embed_document(doc) for doc in self.documents_index]
        return DenseRetriever(
            document_embeddings=embeddings,
            documents=self.documents_index,
            embedder=self.embedder,
        )

    def _oracle(self, labels_path: Path) -> OracleRetriever:
        if not labels_path.exists():
            raise ValueError(
                f"oracle retrieval needs gold labels, but {labels_path} does not exist "
                "(only the dev split has labels)"
            )
        labels = BaseIndex(load_jsonl(str(labels_path), Label))
        return OracleRetriever(documents=self.documents_index, labels_index=labels)

    def answer(self, question: Question) -> Answer:
        context = self.retriever.retrieve(question, self.k)
        return self.generator.generate(question, context)
