"""Tests for the knowledge-graph data layer: the `Triple`/`Fact` records, loading triples
from JSONL, and `normalize_entity`, the key that graph nodes, entity linking and the
groundedness filter all share.

Everything runs on tiny in-memory rows, except the `pack` test, which reads the real
silver KG in data/course_pack_v1.
"""

import dataclasses
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mhragbench.data.base import Document
from mhragbench.data.loader import load_jsonl, write_jsonl
from mhragbench.kg.base import Fact, Triple
from mhragbench.kg.normalize import normalize_entity

PACK = Path(__file__).resolve().parents[1] / "data" / "course_pack_v1"

# A two-hop chain (film -> director -> birth date) written the way the silver KG writes it.
TRIPLE_ROWS = [
    {
        "subject": "Escape from L.A.",
        "relation": "director",
        "object": "John Carpenter",
        "source_doc_id": "p01066",
    },
    {
        "subject": "John Carpenter",
        "relation": "date of birth",
        "object": "January 16, 1948",
        "source_doc_id": "p01750",
    },
    {
        "subject": "1989 Segunda División de Chile",
        "relation": "country of origin",
        "object": "Chile",
        "source_doc_id": "p00008",
    },
]


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def kg_path(tmp_path: Path) -> Path:
    path = tmp_path / "kg.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in TRIPLE_ROWS),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def triple() -> Triple:
    return Triple(**TRIPLE_ROWS[0])


# --------------------------------------------------------------------------- normalize_entity


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # trailing Wikipedia disambiguator is dropped
        ("Captain Blood (1960 film)", "captain blood"),
        ("Alphonse Desjardins (co-operator)", "alphonse desjardins"),
        ("Anne( 1632 – 77)", "anne"),  # noqa: RUF001  (en dash copied from the silver KG)
        # a parenthetical that is not at the end is kept (only its brackets go)
        ("(Romance) in the Digital Age", "romance in the digital age"),
        ("Cable& Wireless (Hong Kong) Ltd.", "cable wireless hong kong ltd"),
        # a name that is only a parenthetical keeps its content instead of becoming ""
        ("(1960)", "1960"),
        # accents stripped, casefolded
        ("1989 Segunda División de Chile", "1989 segunda division de chile"),
        # punctuation split into tokens: "L.A." becomes two tokens
        ("Escape from L.A.", "escape from l a"),
        # surrounding and repeated whitespace collapse
        ("  Captain   Blood  ", "captain blood"),
        ("", ""),
    ],
)
def test_normalize_entity(raw: str, expected: str) -> None:
    assert normalize_entity(raw) == expected


@pytest.mark.parametrize(
    ("a", "b"),
    [
        # question spelling vs KG spelling (dev q0002)
        ("The Third Side Of The River", "The Third Side of the River"),
        # silver-KG object spellings vs the subject node they should reach
        ("'Adud al-Dawla", "Adud al-Dawla"),
        ("Adam& Paul", "Adam & Paul"),
        ("Alex P.", "Alex P"),
        ("Alphonse Desjardins", "Alphonse Desjardins (co-operator)"),
        ("ʿAḍud al-Dawla", "Adud al-Dawla"),
    ],
)
def test_spelling_variants_share_a_key(a: str, b: str) -> None:
    assert normalize_entity(a) == normalize_entity(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("John Carpenter", "John Carpenter Smith"),
        ("Alice", "Alicia"),
    ],
)
def test_different_names_keep_different_keys(a: str, b: str) -> None:
    assert normalize_entity(a) != normalize_entity(b)


def test_normalize_returns_a_string_usable_as_a_dict_key() -> None:
    key = normalize_entity("Escape from L.A.")
    assert isinstance(key, str)
    assert {key: 1}[normalize_entity("escape from l.a.")] == 1


@pytest.mark.parametrize(
    "raw",
    ["Captain Blood (1960 film)", "1989 Segunda División de Chile", "Escape from L.A.", "(1960)"],
)
def test_normalize_is_idempotent(raw: str) -> None:
    once = normalize_entity(raw)
    assert normalize_entity(once) == once


# --------------------------------------------------------------------------- Triple / Fact


def test_triple_fields(triple: Triple) -> None:
    assert triple.subject == "Escape from L.A."
    assert triple.relation == "director"
    assert triple.object == "John Carpenter"
    assert triple.source_doc_id == "p01066"


def test_triple_rejects_extra_keys() -> None:
    with pytest.raises(ValidationError):
        Triple(**TRIPLE_ROWS[0], confidence=0.9)


@pytest.mark.parametrize("missing", ["subject", "relation", "object", "source_doc_id"])
def test_triple_requires_every_key(missing: str) -> None:
    row = {k: v for k, v in TRIPLE_ROWS[0].items() if k != missing}
    with pytest.raises(ValidationError):
        Triple(**row)


def test_triple_is_immutable(triple: Triple) -> None:
    with pytest.raises(ValidationError):
        triple.object = "Kurt Russell"


def test_equal_triples_deduplicate_in_a_set() -> None:
    assert len({Triple(**TRIPLE_ROWS[0]), Triple(**TRIPLE_ROWS[0])}) == 1
    assert len({Triple(**row) for row in TRIPLE_ROWS}) == len(TRIPLE_ROWS)


def test_fact_holds_triple_and_hop(triple: Triple) -> None:
    fact = Fact(triple=triple, hop_n=1)
    assert fact.triple is triple
    assert fact.hop_n == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        fact.hop_n = 2


# --------------------------------------------------------------------------- loading


def test_load_triples_keeps_rows_and_order(kg_path: Path) -> None:
    triples = load_jsonl(str(kg_path), Triple)
    assert triples == [Triple(**row) for row in TRIPLE_ROWS]


def test_load_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "kg.jsonl"
    path.write_text("\n" + json.dumps(TRIPLE_ROWS[0]) + "\n\n", encoding="utf-8")
    assert load_jsonl(str(path), Triple) == [Triple(**TRIPLE_ROWS[0])]


def test_load_rejects_a_row_with_an_unknown_key(tmp_path: Path) -> None:
    path = tmp_path / "kg.jsonl"
    path.write_text(json.dumps({**TRIPLE_ROWS[0], "extra": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_jsonl(str(path), Triple)


def test_write_then_load_round_trips(tmp_path: Path) -> None:
    triples = [Triple(**row) for row in TRIPLE_ROWS]
    path = tmp_path / "out.jsonl"
    write_jsonl(str(path), triples)
    assert load_jsonl(str(path), Triple) == triples
    # non-ASCII names are written as-is, not \u-escaped
    assert "División" in path.read_text(encoding="utf-8")


@pytest.mark.pack
@pytest.mark.skipif(not (PACK / "silver_kg.jsonl").exists(), reason="silver KG not downloaded")
def test_silver_kg_loads() -> None:
    triples = load_jsonl(str(PACK / "silver_kg.jsonl"), Triple)
    doc_ids = {doc.doc_id for doc in load_jsonl(str(PACK / "corpus.jsonl"), Document)}

    assert len(triples) == 19_940
    # provenance: every triple points at a real passage
    assert all(t.source_doc_id in doc_ids for t in triples)
    assert all(t.subject.strip() and t.relation.strip() and t.object.strip() for t in triples)
    # every name normalizes to a non-empty key, so it can become a graph node
    assert all(normalize_entity(t.subject) and normalize_entity(t.object) for t in triples)
