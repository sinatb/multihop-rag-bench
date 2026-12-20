"""Tests for graph facts in the generator: the prompt layout and the shared token budget.

These tests are written before the code (TDD). They pin down these changes to
generator/basic_generator.py and data/base.py:

    BasicGenerator(..., fact_limit: int | None = None)
    BasicGenerator.build_prompt(question, context, facts: Sequence[str] = ())   # fact lines
    BasicGenerator.choose_docs(question, context, facts: Sequence[Fact] = ()) -> PackedContext
    BasicGenerator.generate(question, context=None, facts: Sequence[Fact] = ()) -> Answer
    PackedContext.facts: list[Fact]          # the facts that fit, default []
    AnswerDebug.facts: list[str]             # the fact lines sent to the model, default []
    AnswerDebug.seeds: list[str]             # linked entities, set by the pipeline, default []

Prompt layout (sections joined by a blank line; a section with nothing in it is left out):

    Facts:
    <verbalize(fact)>          one line per fact, in the order given
    ...

    Context:
    [doc_id] title
    text
    ...

    Question: <question>
    Answer:

Without facts, the prompt is exactly the phase 2 prompt.

Packing (all counts use the LLM tokenizer on the whole prompt, as in phase 2):
1. Facts first, in the order given. A fact is kept if the facts so far still fit both
   `fact_limit` and `context_limit`. `fact_limit` caps the tokens the facts add to the prompt:
   tokens(prompt with these facts, no passages) - tokens(prompt with nothing).
2. Then passages, in rank order, while the whole prompt fits `context_limit`.
3. Both stop at the first item that does not fit (a hard cut, as in phase 2).
A limit of None means no limit.

Citations: an id is valid if it labels a kept passage or a kept fact, so a model can cite a
fact whose passage did not fit. `retrieved` is still the passage ranking alone.
"""

import pytest

from mhragbench.data.base import Answer, AnswerDebug, Document, Question
from mhragbench.generator.basic_generator import BasicGenerator
from mhragbench.kg.base import Fact, Triple
from mhragbench.kg.verbalize import verbalize

MODEL_NAME = "Qwen/Qwen3-8B"
SYSTEM_PROMPT = "Answer with a short phrase only."
QUESTION = Question(qid="q1", question="Who is a good boy?", type="compositional")
CONTEXT = [
    Document(doc_id="doc_1", title="Sina", text="sina is a good boy", sentences=[]),
    Document(doc_id="doc_2", title="Boat", text="a boat is not a boy", sentences=[]),
]


def fact(subject: str, relation: str, obj: str, doc: str, hop: int = 1) -> Fact:
    return Fact(
        triple=Triple(subject=subject, relation=relation, object=obj, source_doc_id=doc),
        hop_n=hop,
    )


# F2 comes from doc_3, a passage that is not in the context
F1 = fact("Sina", "occupation", "good boy", "doc_1")
F2 = fact("Sina", "date of birth", "May 1, 2000", "doc_3", hop=2)
FACTS = [F1, F2]
LINES = [verbalize(f) for f in FACTS]
BIG = fact("Sina", "description", "word " * 50, "doc_9")


class FakeClient:
    def __init__(self, response: str = "sina") -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.response

    def count_tokens(self, text: str) -> int:
        # whitespace words stand in for the LLM tokenizer
        return len(text.split())


def tokens(docs: list[Document] = (), facts: list[Fact] = ()) -> int:
    """Tokens of the full prompt built from docs and facts."""
    lines = [verbalize(f) for f in facts]
    return FakeClient().count_tokens(BasicGenerator.build_prompt(QUESTION, list(docs), lines))


def generator(
    context_limit: int | None = None,
    fact_limit: int | None = None,
    reply: str = "sina",
    cite: bool = False,
) -> tuple[BasicGenerator, FakeClient]:
    client = FakeClient(reply)
    gen = BasicGenerator(
        MODEL_NAME,
        SYSTEM_PROMPT,
        client=client,
        context_limit=context_limit,
        fact_limit=fact_limit,
        cite=cite,
    )
    return gen, client


def packed(context_limit=None, fact_limit=None, context=CONTEXT, facts=FACTS):
    gen, _ = generator(context_limit, fact_limit)
    return gen.choose_docs(QUESTION, context, facts)


# --------------------------------------------------------------------------- build_prompt


def test_prompt_with_facts_and_passages() -> None:
    assert BasicGenerator.build_prompt(QUESTION, CONTEXT, LINES) == (
        "Facts:\n"
        f"{LINES[0]}\n"
        f"{LINES[1]}\n"
        "\n"
        "Context:\n"
        "[doc_1] Sina\nsina is a good boy\n"
        "\n"
        "[doc_2] Boat\na boat is not a boy\n"
        "\n"
        "Question: Who is a good boy?\nAnswer:"
    )


def test_prompt_with_facts_only() -> None:
    assert BasicGenerator.build_prompt(QUESTION, [], LINES) == (
        f"Facts:\n{LINES[0]}\n{LINES[1]}\n\nQuestion: Who is a good boy?\nAnswer:"
    )


def test_prompt_without_facts_is_the_phase_2_prompt() -> None:
    assert BasicGenerator.build_prompt(QUESTION, CONTEXT, []) == BasicGenerator.build_prompt(
        QUESTION, CONTEXT
    )
    assert BasicGenerator.build_prompt(QUESTION, CONTEXT).startswith("Context:\n[doc_1] Sina")
    assert BasicGenerator.build_prompt(QUESTION, []) == "Question: Who is a good boy?\nAnswer:"


# --------------------------------------------------------------------------- packing


def test_fact_limit_defaults_to_none() -> None:
    gen = BasicGenerator(MODEL_NAME, SYSTEM_PROMPT, client=FakeClient())
    assert gen.fact_limit is None


def test_no_limits_keep_everything() -> None:
    result = packed()
    assert result.facts == FACTS
    assert result.kept == CONTEXT
    assert result.n_tokens == tokens(CONTEXT, FACTS)


def test_no_facts_packs_like_phase_2() -> None:
    result = packed(context_limit=tokens(CONTEXT[:1]), facts=[])
    assert result.facts == []
    assert result.kept == CONTEXT[:1]


def test_facts_are_packed_before_passages() -> None:
    # room for both facts and nothing else: the facts win over the top passage
    result = packed(context_limit=tokens([], FACTS))
    assert result.facts == FACTS
    assert result.kept == []
    assert result.n_tokens == tokens([], FACTS)


def test_passages_fill_what_the_facts_leave() -> None:
    result = packed(context_limit=tokens(CONTEXT[:1], FACTS))
    assert result.facts == FACTS
    assert result.kept == CONTEXT[:1]


def test_fact_limit_caps_the_facts() -> None:
    limit = tokens([], [F1]) - tokens()  # what F1 adds to the prompt
    result = packed(context_limit=1000, fact_limit=limit)
    assert result.facts == [F1]
    assert result.kept == CONTEXT  # the passages still get the rest of the budget


def test_fact_limit_exactly_on_a_boundary_keeps_that_fact() -> None:
    limit = tokens([], FACTS) - tokens()
    assert packed(fact_limit=limit).facts == FACTS
    assert packed(fact_limit=limit - 1).facts == [F1]


def test_fact_limit_applies_without_a_context_limit() -> None:
    result = packed(context_limit=None, fact_limit=tokens([], [F1]) - tokens())
    assert result.facts == [F1]
    assert result.kept == CONTEXT


def test_context_limit_alone_caps_the_facts() -> None:
    result = packed(context_limit=tokens([], [F1]), fact_limit=None)
    assert result.facts == [F1]
    assert result.kept == []


def test_facts_are_a_hard_cut() -> None:
    # the budget fits F1 + F2 but not BIG between them: stop at BIG, never skip to F2
    result = packed(fact_limit=tokens([], FACTS) - tokens(), facts=[F1, BIG, F2])
    assert result.facts == [F1]


def test_no_room_for_anything_is_closed_book() -> None:
    result = packed(context_limit=tokens([], [F1]) - 1)
    assert result.facts == []
    assert result.kept == []
    assert result.n_tokens == tokens()


@pytest.mark.parametrize("context_limit", [10, 20, 30, 40, 50, 60, 1000])
@pytest.mark.parametrize("fact_limit", [None, 0, 8, 15, 1000])
def test_budget_is_never_exceeded(context_limit: int, fact_limit: int | None) -> None:
    result = packed(context_limit=context_limit, fact_limit=fact_limit)
    assert result.n_tokens == tokens(result.kept, result.facts)
    if result.kept or result.facts:
        assert result.n_tokens <= context_limit
    if fact_limit is not None:
        assert tokens([], result.facts) - tokens() <= fact_limit


# --------------------------------------------------------------------------- generate


def test_generate_sends_the_packed_prompt() -> None:
    gen, client = generator(context_limit=tokens(CONTEXT[:1], FACTS))
    gen.generate(QUESTION, CONTEXT, FACTS)
    assert client.calls == [
        (SYSTEM_PROMPT, BasicGenerator.build_prompt(QUESTION, CONTEXT[:1], LINES))
    ]


def test_generate_without_facts_is_unchanged() -> None:
    gen, client = generator()
    gen.generate(QUESTION, CONTEXT)
    assert client.calls[0][1] == BasicGenerator.build_prompt(QUESTION, CONTEXT)


def test_retrieved_is_the_passage_ranking_only() -> None:
    gen, _ = generator()
    answer = gen.generate(QUESTION, CONTEXT, FACTS)
    assert answer.retrieved == ["doc_1", "doc_2"]  # doc_3 only backs a fact


def test_debug_records_the_fact_lines() -> None:
    gen, _ = generator(context_limit=tokens(CONTEXT[:1], FACTS))
    debug = gen.generate(QUESTION, CONTEXT, FACTS).debug
    assert debug.facts == LINES
    assert debug.kept == ["doc_1"]  # the facts took the room doc_2 would have needed
    assert debug.seeds == []  # the pipeline fills this in


def test_debug_defaults_have_no_facts_or_seeds() -> None:
    debug = AnswerDebug(kept=[], n_tokens=0, raw_response="")
    assert debug.facts == []
    assert debug.seeds == []


# --------------------------------------------------------------------------- citations


def test_citing_a_fact_whose_passage_was_not_packed_is_valid() -> None:
    reply = '{"answer": "May 1, 2000", "cited": ["doc_3"], "abstained": false}'
    gen, _ = generator(reply=reply, cite=True)
    answer = gen.generate(QUESTION, CONTEXT, FACTS)
    assert answer.cited == ["doc_3"]
    assert answer.debug.invalid_cited == []
    assert "doc_3" not in answer.retrieved


def test_citing_a_fact_that_did_not_fit_is_invalid() -> None:
    reply = '{"answer": "May 1, 2000", "cited": ["doc_3", "doc_1"], "abstained": false}'
    gen, _ = generator(fact_limit=tokens([], [F1]) - tokens(), reply=reply, cite=True)
    answer = gen.generate(QUESTION, CONTEXT, FACTS)
    assert answer.cited == ["doc_1"]
    assert answer.debug.invalid_cited == ["doc_3"]


def test_citing_an_unknown_id_is_still_invalid() -> None:
    reply = '{"answer": "sina", "cited": ["p99999"], "abstained": false}'
    gen, _ = generator(reply=reply, cite=True)
    answer = gen.generate(QUESTION, CONTEXT, FACTS)
    assert answer.cited == []
    assert answer.debug.invalid_cited == ["p99999"]


def test_cited_answer_with_facts_is_a_valid_answer() -> None:
    reply = '{"answer": "sina", "cited": ["doc_1", "doc_3"], "abstained": false}'
    gen, _ = generator(reply=reply, cite=True)
    answer = gen.generate(QUESTION, CONTEXT, FACTS)
    assert answer.model_copy(update={"debug": None}) == Answer(
        qid="q1",
        answer="sina",
        retrieved=["doc_1", "doc_2"],
        cited=["doc_1", "doc_3"],
        abstained=False,
    )
