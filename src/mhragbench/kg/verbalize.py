from collections.abc import Sequence

from mhragbench.kg.base import Fact
from mhragbench.retriever.tokenizer import ENGLISH_STOP_WORDS, Tokenizer

_WORDS = Tokenizer(stopwords=ENGLISH_STOP_WORDS)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def verbalize(fact: Fact) -> str:
    t = fact.triple
    subject, relation, obj = _one_line(t.subject), _one_line(t.relation), _one_line(t.object)
    return f"{subject} — {relation} — {obj} [{t.source_doc_id}]"


def rank_facts(facts: Sequence[Fact], question: str) -> list[Fact]:
    question_words = set(_WORDS.tokenize(question))

    def key(fact: Fact) -> tuple[int, int]:
        shared = len(set(_WORDS.tokenize(fact.triple.relation)) & question_words)
        return fact.hop_n, -shared  
    
    return sorted(facts, key=key)
