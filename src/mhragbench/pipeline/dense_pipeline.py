from mhragbench.data.base import Answer, Question
from mhragbench.embedder.simple_embedder import SimpleEmbedder
from mhragbench.pipeline.base import DEFAULT_DATA_DIR, Pipeline
from mhragbench.retriever.dense_retriever import DenseRetriever
from mhragbench.utils.config import LLMConfig


class DensePipeline(Pipeline):
    def __init__(self, config: LLMConfig, data_dir: str = DEFAULT_DATA_DIR) -> None:
        if config.retrieval_conf is None or config.retrieval_conf.k is None:
            raise ValueError("dense retrieval needs settings.retrieval.k")
        if config.embedder_name is None:
            raise ValueError("settings.retrieval is set but models.embedder is null")
        super().__init__(config, data_dir)
        self.k = config.retrieval_conf.k

        # Loading the embedder and calculating the embeddings
        self.embedder = SimpleEmbedder(config.embedder_name)
        embeddings = [self.embedder.embed_document(doc) for doc in self.documents_index]
        self.retriever = DenseRetriever(
            document_embeddings=embeddings,
            documents=self.documents_index,
            embedder=self.embedder,
        )

    def answer(self, question: Question) -> Answer:
        context = self.retriever.retrieve(question, self.k)
        return self.generator.generate(question, context)
