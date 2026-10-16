from pathlib import Path

from mhragbench.data.schema import Answer, Document, Question
from mhragbench.generator.base import LLMClient, LLMConfig
from mhragbench.generator.utils import parse_config


class BasicGenerator:
    """
    Answers a question with a single LLM call: the prompt file is the system prompt and the
    question (plus any context passages) is the user message. No retrieval or reranking.
    """

    def __init__(self, config_path: str, client: LLMClient | None = None) -> None:
        self.config: LLMConfig = parse_config(config_path)
        self.system_prompt = Path(self.config.prompt_file).read_text(encoding="utf-8").strip()
        if client is None:
            # imported lazily so the generator can be used without torch installed
            from mhragbench.generator.transformers_client import TransformersClient

            client = TransformersClient(self.config.model_name)
        self.client = client

    def build_prompt(self, question: Question, context: list[Document]) -> str:
        if not context:
            return f"Question: {question.question}\nAnswer:"
        passages = "\n\n".join(f"[{doc.doc_id}] {doc.title}\n{doc.text}" for doc in context)
        return f"Context:\n{passages}\n\nQuestion: {question.question}\nAnswer:"

    @staticmethod
    def parse_answer(response: str) -> str:
        """Take the first non-empty line of the response and drop a leading 'Answer:'."""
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
