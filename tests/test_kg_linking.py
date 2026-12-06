"""Tests for `EntityLinker` (mhragbench/kg/linking.py): finding graph nodes in a question.

These tests are written before the code (TDD). They pin down this API:

    class EntityLinker:
        def __init__(self, graph: KnowledgeGraph, max_ngram: int = 12,
                     stopwords: frozenset[str] = ENGLISH_STOP_WORDS) -> None
        def link(self, text: str) -> list[str]   # node keys, in order of appearance

Linking rules:
- The question is split with the same normalization as the graph:
  `normalize_entity(text).split()`. Every candidate span is those tokens joined by spaces.
- Only subject nodes (`graph.subjects`) can be linked. Object-only nodes are values such as
  "Chile" or "1996", and linking them would add noise.
- Leftmost-longest: scan the tokens left to right; at each position take the longest span
  (at most `max_ngram` tokens) that is a subject node, then continue after it. Matches never
  overlap.
- A span made only of stop words is never linked (a film called "It" must not match "it").
- Each key is returned once.
"""

import json
from pathlib import Path

import pytest

from mhragbench.kg.base import Triple
from mhragbench.kg.graph import KnowledgeGraph
from mhragbench.kg.linking import EntityLinker

PACK = Path(__file__).resolve().parents[1] / "data" / "course_pack_v1"

Q0002 = (
    "Which film has the director who was born later, "
    "The Third Side Of The River or Escape From L.A.?"
)


def t(subject: str, relation: str, obj: str, doc: str) -> Triple:
    return Triple(subject=subject, relation=relation, object=obj, source_doc_id=doc)


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def graph() -> KnowledgeGraph:
    return KnowledgeGraph(
        [
            t("Escape from L.A.", "director", "John Carpenter", "p01066"),
            t("Escape (2012 film)", "director", "Someone", "p00800"),
            t("John Carpenter", "date of birth", "January 16, 1948", "p01750"),
            t("The Third Side of the River", "director", "Celina Murga", "p03489"),
            t("Celina Murga", "date of birth", "April 6, 1973", "p00620"),
            t("Halloween (1978 film)", "director", "John Carpenter", "p00500"),
            t("It (2017 film)", "director", "Andy Muschietti", "p00700"),
            t("1989 Segunda División de Chile", "country of origin", "Chile", "p00008"),
        ]
    )


@pytest.fixture
def linker(graph: KnowledgeGraph) -> EntityLinker:
    return EntityLinker(graph)


# --------------------------------------------------------------------------- link


def test_links_both_entities_of_a_comparison_in_order(linker: EntityLinker) -> None:
    assert linker.link(Q0002) == ["the third side of the river", "escape from l a"]


def test_matching_ignores_case_accents_and_punctuation(linker: EntityLinker) -> None:
    question = "Which country is 1989 SEGUNDA DIVISION DE CHILE from?"
    assert linker.link(question) == ["1989 segunda division de chile"]


def test_longest_match_wins(linker: EntityLinker) -> None:
    # "Escape" is a node too, but "Escape From L.A." covers it
    assert linker.link("Who directed Escape From L.A.?") == ["escape from l a"]


def test_shorter_node_matches_when_the_longer_is_absent(linker: EntityLinker) -> None:
    assert linker.link("Who directed Escape?") == ["escape"]


def test_question_parenthetical_does_not_block_the_match(linker: EntityLinker) -> None:
    assert linker.link("Who directed Halloween (1978 film)?") == ["halloween"]


def test_object_only_nodes_are_not_linked(linker: EntityLinker) -> None:
    # "chile" is a node, but only ever an object
    assert linker.link("Was John Carpenter born in Chile?") == ["john carpenter"]


def test_stop_word_spans_are_not_linked(linker: EntityLinker) -> None:
    # the film "It (2017 film)" normalizes to "it"
    assert linker.link("Who directed it?") == []
    assert linker.link("Is it true that Celina Murga directed it?") == ["celina murga"]


def test_each_key_is_returned_once(linker: EntityLinker) -> None:
    question = "Is Celina Murga older than John Carpenter, or is Celina Murga younger?"
    assert linker.link(question) == ["celina murga", "john carpenter"]


def test_no_entity_returns_empty(linker: EntityLinker) -> None:
    assert linker.link("Who was born later?") == []
    assert linker.link("") == []


def test_max_ngram_limits_span_length(graph: KnowledgeGraph) -> None:
    short = EntityLinker(graph, max_ngram=3)
    # "escape from l a" is 4 tokens, so only "escape" fits
    assert short.link("Who directed Escape From L.A.?") == ["escape"]
    assert short.link(Q0002) == ["escape"]


def test_links_are_subject_nodes(graph: KnowledgeGraph, linker: EntityLinker) -> None:
    for key in linker.link(Q0002 + " Halloween Celina Murga Chile"):
        assert key in graph.subjects


# --------------------------------------------------------------------------- silver KG


@pytest.fixture(scope="module")
def silver_linker() -> EntityLinker:
    path = PACK / "silver_kg.jsonl"
    if not path.exists():
        pytest.skip("silver KG not downloaded")
    return EntityLinker(KnowledgeGraph.from_jsonl(str(path)))


@pytest.mark.pack
def test_silver_links_q0002(silver_linker: EntityLinker) -> None:
    assert silver_linker.link(Q0002) == ["the third side of the river", "escape from l a"]


@pytest.mark.pack
def test_silver_links_most_dev_questions(silver_linker: EntityLinker) -> None:
    rows = (PACK / "questions_dev.jsonl").read_text("utf-8").splitlines()
    questions = [json.loads(row)["question"] for row in rows if row.strip()]
    linked = sum(bool(silver_linker.link(q)) for q in questions)
    assert linked / len(questions) >= 0.9
