from mhragbench.data.base import Answer, Question
from mhragbench.pipeline.base import Pipeline


class ClosedBookPipeline(Pipeline):
    def answer(self, question: Question) -> Answer:
        return self.generator.generate(question)
