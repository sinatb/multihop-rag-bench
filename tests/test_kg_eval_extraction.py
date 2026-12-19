"""Tests for mhragbench/kg/eval_extraction.py: scoring extracted triples against the dev
evidence_triples.

Gold: each evidence triple is placed in the gold passage of its question whose title equals
its subject (both through `normalize_entity`); triples whose subject matches no gold title are
counted as unmapped. Only gold triples in the 200 subset passages count, and a triple shared by
several questions counts once.

Matches are within the same passage (gold passage == the extracted triple's source_doc_id):
- strict: same normalized subject, same relation, same normalized object;
- pair: the same two normalized entities, any relation, either direction.
A gold passage is covered when at least one of its gold triples is found at pair level.

Precision comes from the hand-labelled precision_sample.csv (column `correct`, 1/0, yes/no),
with a 95 % Wilson interval.
"""

import json
from pathlib import Path

import pytest

from mhragbench.data.base import Document, Label
from mhragbench.data.loader import load_jsonl
from mhragbench.kg.base import Triple
from mhragbench.kg.eval_extraction import (
    GoldTriple,
    evaluate,
    gold_triples,
    main,
    match_gold,
    missed,
    read_precision,
    wilson,
)

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data" / "course_pack_v1"


def doc(doc_id: str, title: str) -> Document:
    return Document(doc_id=doc_id, title=title, text=title, sentences=[title])


CORPUS = {
    d.doc_id: d
    for d in [
        doc("p1", "Escape from L.A."),
        doc("p2", "John Carpenter"),
        doc("p3", "The Third Side of the River"),
        doc("p4", "Celina Murga"),
    ]
}
LABELS = [
    Label(
        qid="q1",
        answer="x",
        gold_doc_ids=["p1", "p2", "p3", "p4"],
        evidence_triples=[
            ("Escape from L.A.", "director", "John Carpenter"),
            ("The Third Side Of The River", "director", "Celina Murga"),  # title case differs
            ("John Carpenter", "date of birth", "January 16, 1948"),
            ("Celina Murga", "date of birth", "April 6, 1973"),
        ],
        type="bridge_comparison",
    ),
    Label(
        qid="q2",
        answer="x",
        gold_doc_ids=["p1", "p2"],
        evidence_triples=[
            ("Escape from L.A.", "director", "John Carpenter"),  # same as in q1
            ("Carpenter", "spouse", "Sandy King"),  # no gold title "Carpenter": unmapped
        ],
        type="compositional",
    ),
]
SUBSET = ["p1", "p2", "p3"]  # p4 is not in the subset


def triple(s: str, r: str, o: str, d: str) -> Triple:
    return Triple(subject=s, relation=r, object=o, source_doc_id=d)


# --------------------------------------------------------------------------- gold


def test_gold_triples_map_by_title_and_dedupe() -> None:
    gold, unmapped = gold_triples(LABELS, CORPUS)
    assert gold == [
        GoldTriple("p1", "Escape from L.A.", "director", "John Carpenter"),
        GoldTriple("p3", "The Third Side Of The River", "director", "Celina Murga"),
        GoldTriple("p2", "John Carpenter", "date of birth", "January 16, 1948"),
        GoldTriple("p4", "Celina Murga", "date of birth", "April 6, 1973"),
    ]
    assert unmapped == 1


def test_gold_maps_only_to_the_questions_own_gold_passages() -> None:
    label = Label(
        qid="q",
        answer="x",
        gold_doc_ids=["p1"],
        evidence_triples=[("John Carpenter", "date of birth", "1948")],
        type="compositional",
    )
    assert gold_triples([label], CORPUS) == ([], 1)


# --------------------------------------------------------------------------- matching


def test_strict_needs_relation_and_passage() -> None:
    gold = [GoldTriple("p1", "Escape from L.A.", "director", "John Carpenter")]
    assert match_gold(gold, [triple("escape from L.A", "director", "John  Carpenter.", "p1")])[
        0
    ].strict
    assert not match_gold(gold, [triple("Escape from L.A.", "performer", "John Carpenter", "p1")])[
        0
    ].strict
    assert not match_gold(gold, [triple("Escape from L.A.", "director", "John Carpenter", "p9")])[
        0
    ].strict


def test_pair_ignores_relation_and_direction() -> None:
    gold = [GoldTriple("p1", "Escape from L.A.", "director", "John Carpenter")]
    for t in [
        triple("Escape from L.A.", "performer", "John Carpenter", "p1"),
        triple("John Carpenter", "director", "Escape from L.A.", "p1"),  # reversed
    ]:
        match = match_gold(gold, [t])[0]
        assert match.pair
        assert not match.strict
    assert not match_gold(gold, [triple("Escape from L.A.", "director", "Kurt Russell", "p1")])[
        0
    ].pair


def test_trailing_parenthetical_is_ignored() -> None:
    gold = [GoldTriple("p1", "Halloween", "director", "John Carpenter")]
    assert match_gold(gold, [triple("Halloween (1978 film)", "director", "John Carpenter", "p1")])[
        0
    ].strict


# --------------------------------------------------------------------------- evaluate


def test_evaluate_counts() -> None:
    triples = [
        triple("Escape from L.A.", "director", "John Carpenter", "p1"),  # strict
        triple("Celina Murga", "director", "The Third Side of the River", "p3"),  # pair only
        triple("John Carpenter", "occupation", "filmmaker", "p2"),  # no match, p2 has triples
        triple("Celina Murga", "date of birth", "April 6, 1973", "p4"),  # outside the subset
    ]
    report = evaluate(triples, LABELS, CORPUS, SUBSET)
    assert report["triples"] == 3
    assert report["evidence_triples"] == 6
    assert report["evidence_unmapped"] == 1
    assert report["gold_triples"] == 3
    assert report["strict_found"] == 1
    assert report["strict_recall"] == pytest.approx(1 / 3)
    assert report["pair_found"] == 2
    assert report["pair_recall"] == pytest.approx(2 / 3)
    assert report["gold_passages"] == 3
    assert report["gold_passages_with_triples"] == 3
    assert report["gold_passages_covered"] == 2
    assert report["passage_coverage"] == pytest.approx(2 / 3)
    assert report["by_relation"] == {
        "director": {"gold": 2, "strict": 1, "pair": 2},
        "date of birth": {"gold": 1, "strict": 0, "pair": 0},
    }


def test_evaluate_nothing_extracted() -> None:
    report = evaluate([], LABELS, CORPUS, SUBSET)
    assert report["strict_recall"] == 0
    assert report["passage_coverage"] == 0
    assert evaluate([], [], CORPUS, SUBSET)["strict_recall"] is None


def test_missed_lists_what_was_extracted_instead() -> None:
    gold = [
        GoldTriple("p1", "Escape from L.A.", "director", "John Carpenter"),
        GoldTriple("p2", "John Carpenter", "date of birth", "January 16, 1948"),
    ]
    triples = [
        triple("Escape from L.A.", "director", "John Carpenter", "p1"),
        triple("John Carpenter", "date of birth", "1948", "p2"),
    ]
    assert missed(match_gold(gold, triples), triples) == [
        {
            "doc_id": "p2",
            "gold": ["John Carpenter", "date of birth", "January 16, 1948"],
            "pair_found": False,
            "extracted": [["John Carpenter", "date of birth", "1948"]],
        }
    ]


# --------------------------------------------------------------------------- precision


def test_wilson() -> None:
    low, high = wilson(24, 30)
    assert low == pytest.approx(0.627, abs=1e-3)
    assert high == pytest.approx(0.905, abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(30, 30)[1] == 1.0


def test_read_precision(tmp_path: Path) -> None:
    path = tmp_path / "precision_sample.csv"
    path.write_text(
        "subject,relation,object,source_doc_id,passage,correct\n"
        'A,director,B,p1,"text, with comma",1\n'
        "A,director,C,p1,text,0\n"
        "A,director,D,p1,text, yes \n"
        "A,director,E,p1,text,\n",
        encoding="utf-8",
    )
    result = read_precision(path)
    assert result["labelled"] == 3
    assert result["unlabelled"] == 1
    assert result["correct"] == 2
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["ci95"] == list(wilson(2, 3))


def test_read_precision_rejects_unknown_labels(tmp_path: Path) -> None:
    path = tmp_path / "precision_sample.csv"
    path.write_text("subject,correct\nA,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_precision(path)


# --------------------------------------------------------------------------- the real pack


pack_missing = pytest.mark.skipif(
    not (PACK / "silver_kg.jsonl").exists(), reason="course pack missing"
)


@pack_missing
def test_dev_gold_on_the_subset() -> None:
    corpus = {d.doc_id: d for d in load_jsonl(str(PACK / "corpus.jsonl"), Document)}
    labels = load_jsonl(str(PACK / "labels_dev.jsonl"), Label)
    subset = set((PACK / "kg_subset_passages.txt").read_text(encoding="utf-8").split())
    gold, unmapped = gold_triples(labels, corpus)
    assert unmapped == 33
    in_subset = [g for g in gold if g.doc_id in subset]
    assert len(in_subset) == 138
    assert len({g.doc_id for g in in_subset}) == 135


@pack_missing
def test_main_scores_the_silver_kg_against_itself(tmp_path: Path) -> None:
    report = main(str(PACK / "silver_kg.jsonl"), str(PACK), out_dir=str(tmp_path))
    assert report["extracted"] == report["silver"]
    assert 0 < report["silver"]["strict_recall"] <= report["silver"]["pair_recall"] <= 1
    assert json.loads((tmp_path / "eval.json").read_text(encoding="utf-8")) == report
    rows = (tmp_path / "missed.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == report["silver"]["gold_triples"] - report["silver"]["strict_found"]
