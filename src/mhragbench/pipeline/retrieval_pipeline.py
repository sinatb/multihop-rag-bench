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
        labels_path = Path(data_dir) / f"labels_{config.split}.jsonl"

        match conf.method:
            case "dense":
                self.retriever = self._dense(config.embedder_name, conf.include_title)
            case "bm25":
                self.retriever = BM25Retriever(self.documents_index)
            case "hybrid":
                self.retriever = HybridRetriever(
                    [
                        self._dense(config.embedder_name, conf.include_title),
                        BM25Retriever(self.documents_index),
                    ],
                    self.documents_index,
                )
            case "oracle":
                labels = self._labels(labels_path, "oracle retrieval")
                self.retriever = OracleRetriever(
                    documents=self.documents_index, labels_index=labels
                )
            case _:
                raise ValueError(f"RetrievalPipeline does not handle method '{conf.method}'")

        self.masked_labels = (
            self._labels(labels_path, "gold masking") if config.masking == "gold" else None
        )

    def _dense(self, embedder_name: str, include_title: bool = False) -> DenseRetriever:
        self.embedder = SimpleEmbedder(embedder_name, include_title=include_title)
        embeddings = self.embedder.embed_documents(list(self.documents_index))
        return DenseRetriever(
            document_embeddings=embeddings,
            documents=self.documents_index,
            embedder=self.embedder,
        )

    @staticmethod
    def _labels(labels_path: Path, purpose: str) -> BaseIndex[Label]:
        if not labels_path.exists():
            raise ValueError(
                f"{purpose} needs gold labels, but {labels_path} does not exist "
                "(only the dev split has labels)"
            )
        return BaseIndex(load_jsonl(str(labels_path), Label))

    def answer(self, question: Question) -> Answer:
        exclude = []
        if self.masked_labels is not None:
            exclude = self.masked_labels[question.qid].gold_doc_ids
        context = self.retriever.retrieve(question, self.k, exclude=exclude)
        return self.generator.generate(question, context)
