from mhragbench.data.schema import Document, Question


class DenseRetriever:
    def retrieve(self, question: Question, k: int) -> list[Document]: ...
