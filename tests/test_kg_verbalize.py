"""Tests for mhragbench/kg/verbalize.py: turning graph facts into prompt lines (core mechanism C).

These tests are written before the code (TDD). They pin down this API:

    def verbalize(fact: Fact) -> str
        # "Escape from L.A. — director — John Carpenter [p01066]"

    def rank_facts(facts: Sequence[Fact], question: str) -> list[Fact]
        # the order facts go into the prompt; returns a new list

Verbalization rules:
- Format: `subject — relation — object [source_doc_id]`, with an em dash (U+2014) between
  spaces. The `[pid]` is the passage the fact came from, so the model can cite it.
- The triple's own spelling is used, not the normalized key: "Halloween (1978 film)",
  not "halloween".
- Whitespace inside a field (newlines, tabs, runs of spaces) collapses to one space and the
  ends are trimmed, so a fact is always exactly one line.

Ranking rules (facts that don't fit the token budget are cut from the end):
- Lower hop first: a fact next to a question entity beats one found through a bridge.
- Within a hop, facts whose relation shares more words with the question come first. Words
  are compared after tokenizing with stop words removed:
  `Tokenizer(stopwords=ENGLISH_STOP_WORDS).tokenize(...)`, counting distinct shared words.
- Otherwise the input (BFS) order is kept: the sort is stable.
"""

import pytest

from mhragbench.kg.base import Fact, Triple
from mhragbench.kg.verbalize import rank_facts, verbalize


def fact(subject: str, relation: str, obj: str, doc: str, hop: int = 1) -> Fact:
    return Fact(
        triple=Triple(subject=subject, relation=relation, object=obj, source_doc_id=doc),
        hop_n=hop,
    )


# --------------------------------------------------------------------------- verbalize


def test_verbalize_format() -> None:
    line = verbalize(fact("Escape from L.A.", "director", "John Carpenter", "p01066"))
    assert line == "Escape from L.A. — director — John Carpenter [p01066]"


def test_verbalize_keeps_the_original_spelling() -> None:
    line = verbalize(fact("Halloween (1978 film)", "director", "John Carpenter", "p00500"))
    assert line == "Halloween (1978 film) — director — John Carpenter [p00500]"


def test_verbalize_keeps_non_ascii_names() -> None:
    line = verbalize(fact("1989 Segunda División de Chile", "country of origin", "Chile", "p8"))
    assert line == "1989 Segunda División de Chile — country of origin — Chile [p8]"


@pytest.mark.parametrize(
    ("subject", "relation", "obj"),
    [
        ("John\nCarpenter", "date of birth", "January 16, 1948"),
        ("John Carpenter", "date  of\tbirth", "January 16, 1948"),
        ("  John Carpenter ", "date of birth", " January 16,\n1948 "),
    ],
)
def test_verbalize_is_always_one_line(subject: str, relation: str, obj: str) -> None:
    line = verbalize(fact(subject, relation, obj, "p01750"))
    assert line == "John Carpenter — date of birth — January 16, 1948 [p01750]"
    assert "\n" not in line


def test_verbalize_does_not_depend_on_hop() -> None:
    hop1 = fact("Celina Murga", "date of birth", "April 6, 1973", "p00620", hop=1)
    hop2 = fact("Celina Murga", "date of birth", "April 6, 1973", "p00620", hop=2)
    assert verbalize(hop1) == verbalize(hop2)


# --------------------------------------------------------------------------- rank_facts

QUESTION = "Who is the director of Escape from L.A.?"


def test_lower_hop_comes_first() -> None:
    # the hop-2 fact matches the question better, but hop still wins
    far = fact("Halloween", "director", "John Carpenter", "p3", hop=2)
    near = fact("Escape from L.A.", "publication date", "1996", "p1", hop=1)
    assert rank_facts([far, near], QUESTION) == [near, far]


def test_relation_matching_the_question_comes_first_within_a_hop() -> None:
    date = fact("Escape from L.A.", "publication date", "1996", "p1")
    director = fact("Escape from L.A.", "director", "John Carpenter", "p1")
    assert rank_facts([date, director], QUESTION) == [director, date]


def test_more_shared_words_rank_higher() -> None:
    question = "What is the place of birth of the director of Escape from L.A.?"
    date = fact("John Carpenter", "date of birth", "January 16, 1948", "p2")  # birth
    place = fact("John Carpenter", "place of birth", "Carthage", "p2")  # place, birth
    assert rank_facts([date, place], question) == [place, date]


def test_matching_ignores_case_and_stop_words() -> None:
    # "of" is a stop word: "date of birth" shares only "birth" with this question
    question = "WHAT IS THE DATE OF BIRTH OF John Carpenter?"
    spouse = fact("John Carpenter", "spouse", "Sandy King", "p2")
    birth = fact("John Carpenter", "date of birth", "January 16, 1948", "p2")
    assert rank_facts([spouse, birth], question) == [birth, spouse]


def test_ties_keep_bfs_order() -> None:
    facts = [
        fact("Escape from L.A.", "composer", "John Carpenter", "p1"),
        fact("Escape from L.A.", "country of origin", "American", "p1"),
        fact("Escape from L.A.", "performer", "Kurt Russell", "p1"),
    ]
    assert rank_facts(facts, "Is Escape from L.A. older than Halloween?") == facts


def test_rank_returns_a_new_list() -> None:
    facts = [
        fact("Escape from L.A.", "publication date", "1996", "p1"),
        fact("Escape from L.A.", "director", "John Carpenter", "p1"),
    ]
    before = list(facts)
    ranked = rank_facts(facts, QUESTION)
    assert ranked is not facts
    assert facts == before


def test_rank_empty() -> None:
    assert rank_facts([], QUESTION) == []
