from mhragbench.data.base import Answer, Document, Question
from mhragbench.generator.base import LLMClient


class BasicGenerator:
    def __init__(
        self,
        model_name: str,
        system_prompt: str,
        client: LLMClient | None = None,
        context_limit: int | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        if client is None:
            # imported lazily so the generator can be used without torch installed
            from mhragbench.generator.transformers_client import TransformersClient

            client = TransformersClient(model_name)
        self.client = client
        self.context_limit = context_limit

    @staticmethod
    def render_prompt(question: Question, context: list[Document]) -> str:
        if not context:
            return f"Question: {question.question}\nAnswer:"
        passages = "\n\n".join(f"[{doc.doc_id}] {doc.title}\n{doc.text}" for doc in context)
        return f"Context:\n{passages}\n\nQuestion: {question.question}\nAnswer:"

    def build_prompt(self, question: Question, context: list[Document]) -> str:
        if self.context_limit is None:
            return self.render_prompt(question, context)
        kept: list[Document] = []
        for doc in context:
            if (
                self.client.count_tokens(self.render_prompt(question, [*kept, doc]))
                > self.context_limit
            ):
                break
            kept.append(doc)
        return self.render_prompt(question, kept)

    @staticmethod
    def parse_answer(response: str) -> str:
        for line in response.splitlines():
            line = line.strip()
            if line:
                if line.lower().startswith("answer:"):
                    line = line[len("answer:") :].strip()
                return line
        return ""

    def generate(self, question: Question, context: list[Document] | None = None) -> Answer:
        context = context or []
        prompt = self.build_prompt(question, context)
        response = self.client.complete(self.system_prompt, prompt)
        return Answer(
            qid=question.qid,
            answer=self.parse_answer(response),
            retrieved=[doc.doc_id for doc in context],
        )
