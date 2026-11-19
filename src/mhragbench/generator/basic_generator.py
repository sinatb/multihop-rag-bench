from dataclasses import dataclass

from mhragbench.data.base import Answer, AnswerDebug, Document, Question
from mhragbench.generator.base import LLMClient
from mhragbench.generator.parsing import parse_cited_response


@dataclass(frozen=True)
class PackedContext:
    kept: list[Document]
    n_tokens: int


class BasicGenerator:
    def __init__(
        self,
        model_name: str,
        system_prompt: str,
        client: LLMClient | None = None,
        context_limit: int | None = None,
        cite: bool = False,
        max_new_tokens: int = 32,
    ) -> None:
        self.system_prompt = system_prompt
        if client is None:
            # imported lazily so the generator can be used without torch installed
            from mhragbench.generator.transformers_client import TransformersClient

            client = TransformersClient(model_name, max_tokens=max_new_tokens)
        self.client = client
        self.context_limit = context_limit
        self.cite = cite

    @staticmethod
    def build_prompt(question: Question, context: list[Document]) -> str:
        if not context:
            return f"Question: {question.question}\nAnswer:"
        passages = "\n\n".join(f"[{doc.doc_id}] {doc.title}\n{doc.text}" for doc in context)
        return f"Context:\n{passages}\n\nQuestion: {question.question}\nAnswer:"

    def choose_docs(self, question: Question, context: list[Document]) -> PackedContext:
        if self.context_limit is None:
            return PackedContext(
                kept=list(context),
                n_tokens=self.client.count_tokens(self.build_prompt(question, context)),
            )
        kept: list[Document] = []
        n_tokens = self.client.count_tokens(self.build_prompt(question, []))
        for doc in context:
            candidate = self.client.count_tokens(self.build_prompt(question, [*kept, doc]))
            if candidate > self.context_limit:
                break
            kept.append(doc)
            n_tokens = candidate
        return PackedContext(kept=kept, n_tokens=n_tokens)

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
        packed = self.choose_docs(question, context)
        prompt = self.build_prompt(question, packed.kept)
        response = self.client.complete(self.system_prompt, prompt)
        retrieved = [doc.doc_id for doc in context]
        kept = [doc.doc_id for doc in packed.kept]
        if not self.cite:
            debug = AnswerDebug(kept=kept, n_tokens=packed.n_tokens, raw_response=response)
            return Answer(
                qid=question.qid,
                answer=self.parse_answer(response),
                retrieved=retrieved,
                debug=debug,
            )
        parsed = parse_cited_response(response, kept)
        debug = AnswerDebug(
            kept=kept,
            n_tokens=packed.n_tokens,
            raw_response=response,
            parse_ok=parsed.parse_ok,
            invalid_cited=parsed.invalid_cited,
        )
        return Answer(
            qid=question.qid,
            answer=parsed.answer,
            retrieved=retrieved,
            cited=parsed.cited,
            abstained=parsed.abstained,
            debug=debug,
        )
