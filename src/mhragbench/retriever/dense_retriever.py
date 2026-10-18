from mhragbench.data.schema import Document, Question


class DenseRetriever:
    def __init__(
        self,
    ): ...
    def retrieve(self, question: Question, k: int) -> list[Document]: ...
