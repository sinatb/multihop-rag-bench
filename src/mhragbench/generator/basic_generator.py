from collections.abc import Sequence
from dataclasses import dataclass, field

from mhragbench.data.base import Answer, AnswerDebug, Document, Question
from mhragbench.generator.base import LLMClient
from mhragbench.generator.parsing import parse_cited_response
from mhragbench.kg.base import Fact
from mhragbench.kg.verbalize import verbalize


@dataclass(frozen=True)
class PackedContext:
    kept: list[Document]
    n_tokens: int
    facts: list[Fact] = field(default_factory=list)


class BasicGenerator:
    def __init__(
        self,
        model_name: str,
        system_prompt: str,
        client: LLMClient | None = None,
        context_limit: int | None = None,
        cite: bool = False,
        max_new_tokens: int = 32,
        fact_limit: int | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        if client is None:
            # imported lazily so the generator can be used without torch installed
            from mhragbench.generator.transformers_client import TransformersClient

            client = TransformersClient(model_name, max_tokens=max_new_tokens)
        self.client = client
        self.context_limit = context_limit
        # tokens the facts may add to the prompt, inside context_limit
        self.fact_limit = fact_limit
        self.cite = cite

    @staticmethod
    def build_prompt(question: Question, context: list[Document], facts: Sequence[str] = ()) -> str:
        sections = []
        if facts:
            sections.append("Facts:\n" + "\n".join(facts))
        if context:
            passages = "\n\n".join(f"[{doc.doc_id}] {doc.title}\n{doc.text}" for doc in context)
            sections.append(f"Context:\n{passages}")
        sections.append(f"Question: {question.question}\nAnswer:")
        return "\n\n".join(sections)

    def _fits(self, n_tokens: int) -> bool:
        return self.context_limit is None or n_tokens <= self.context_limit

    def choose_docs(
        self, question: Question, context: list[Document], facts: Sequence[Fact] = ()
    ) -> PackedContext:
        count = self.client.count_tokens
        empty = count(self.build_prompt(question, []))

        kept_facts: list[Fact] = []
        lines: list[str] = []
        for fact in facts:
            candidate = [*lines, verbalize(fact)]
            n_tokens = count(self.build_prompt(question, [], candidate))
            if self.fact_limit is not None and n_tokens - empty > self.fact_limit:
                break
            if not self._fits(n_tokens):
                break
            kept_facts.append(fact)
            lines = candidate

        kept: list[Document] = []
        for doc in context:
            if not self._fits(count(self.build_prompt(question, [*kept, doc], lines))):
                break
            kept.append(doc)

        n_tokens = count(self.build_prompt(question, kept, lines))
        return PackedContext(kept=kept, n_tokens=n_tokens, facts=kept_facts)

    @staticmethod
    def parse_answer(response: str) -> str:
        for line in response.splitlines():
            line = line.strip()
            if line:
                if line.lower().startswith("answer:"):
                    line = line[len("answer:") :].strip()
                return line
        return ""

    def generate(
        self,
        question: Question,
        context: list[Document] | None = None,
        facts: Sequence[Fact] = (),
    ) -> Answer:
        context = context or []
        packed = self.choose_docs(question, context, facts)
        lines = [verbalize(fact) for fact in packed.facts]
        prompt = self.build_prompt(question, packed.kept, lines)
        response = self.client.complete(self.system_prompt, prompt)
        retrieved = [doc.doc_id for doc in context]
        kept = [doc.doc_id for doc in packed.kept]
        if not self.cite:
            debug = AnswerDebug(
                kept=kept, n_tokens=packed.n_tokens, raw_response=response, facts=lines
            )
            return Answer(
                qid=question.qid,
                answer=self.parse_answer(response),
                retrieved=retrieved,
                debug=debug,
            )
        allowed = {*kept, *(fact.triple.source_doc_id for fact in packed.facts)}
        parsed = parse_cited_response(response, allowed)
        debug = AnswerDebug(
            kept=kept,
            n_tokens=packed.n_tokens,
            raw_response=response,
            parse_ok=parsed.parse_ok,
            invalid_cited=parsed.invalid_cited,
            facts=lines,
        )
        return Answer(
            qid=question.qid,
            answer=parsed.answer,
            retrieved=retrieved,
            cited=parsed.cited,
            abstained=parsed.abstained,
            debug=debug,
        )
