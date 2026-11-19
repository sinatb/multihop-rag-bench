from pathlib import Path

from mhragbench.data.base import Answer, Document, Label, Question
from mhragbench.data.loader import BaseIndex, load_jsonl
from mhragbench.embedder.simple_embedder import SimpleEmbedder
from mhragbench.pipeline.base import DEFAULT_DATA_DIR, Pipeline
from mhragbench.retriever.base import Retriever
from mhragbench.retriever.bm25_retriever import BM25Retriever
from mhragbench.retriever.dense_retriever import DenseRetriever
from mhragbench.retriever.fusion import HybridRetriever
from mhragbench.retriever.oracle_retriever import OracleRetriever
from mhragbench.retriever.sentence_pool import MaxPoolRetriever, sentence_index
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
        # creating index for sentences
        self.units = sentence_index(self.documents_index) if conf.unit == "sentence" else None

        match conf.method:
            case "dense":
                self.retriever = self._dense(config.embedder_name, conf.include_title)
            case "bm25":
                self.retriever = self._bm25()
            case "hybrid":
                self.retriever = HybridRetriever(
                    [self._dense(config.embedder_name, conf.include_title), self._bm25()],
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

    def _index(self) -> BaseIndex[Document]:
        return self.documents_index if self.units is None else self.units

    def _pooled(self, retriever: Retriever) -> Retriever:
        if self.units is None:
            return retriever
        return MaxPoolRetriever(retriever, self.documents_index, self.units)

    def _dense(self, embedder_name: str, include_title: bool = False) -> Retriever:
        index = self._index()
        self.embedder = SimpleEmbedder(embedder_name, include_title=include_title)
        embeddings = self.embedder.embed_documents(list(index))
        return self._pooled(
            DenseRetriever(document_embeddings=embeddings, documents=index, embedder=self.embedder)
        )

    def _bm25(self) -> Retriever:
        return self._pooled(BM25Retriever(self._index()))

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
