import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mhragbench.data.base import Document, Label
from mhragbench.data.loader import load_jsonl
from mhragbench.kg.base import Triple
from mhragbench.kg.normalize import normalize_entity

_YES = {"1", "y", "yes", "true", "correct"}
_NO = {"0", "n", "no", "false", "wrong"}


@dataclass(frozen=True)
class GoldTriple:
    doc_id: str
    subject: str
    relation: str
    object: str

    @property
    def strict_key(self) -> tuple[str, str, str, str]:
        return (
            self.doc_id,
            normalize_entity(self.subject),
            self.relation,
            normalize_entity(self.object),
        )

    @property
    def pair_key(self) -> tuple[str, frozenset[str]]:
        return (
            self.doc_id,
            frozenset((normalize_entity(self.subject), normalize_entity(self.object))),
        )


@dataclass(frozen=True)
class GoldMatch:
    gold: GoldTriple
    strict: bool
    pair: bool


def _strict_key(t: Triple) -> tuple[str, str, str, str]:
    return (t.source_doc_id, normalize_entity(t.subject), t.relation, normalize_entity(t.object))


def _pair_key(t: Triple) -> tuple[str, frozenset[str]]:
    return (t.source_doc_id, frozenset((normalize_entity(t.subject), normalize_entity(t.object))))


def gold_triples(
    labels: Iterable[Label], corpus: Mapping[str, Document]
) -> tuple[list[GoldTriple], int]:
    """Evidence triples placed in the gold passage whose title is their subject.

    Returns the distinct mapped triples (first appearance order) and the number of evidence
    triples that matched no gold passage title.
    """
    gold: dict[tuple, GoldTriple] = {}
    unmapped = 0
    for label in labels:
        titles = {normalize_entity(corpus[d].title): d for d in label.gold_doc_ids}
        for subject, relation, obj in label.evidence_triples:
            doc_id = titles.get(normalize_entity(subject))
            if doc_id is None:
                unmapped += 1
                continue
            triple = GoldTriple(doc_id, subject, relation, obj)
            gold.setdefault(triple.strict_key, triple)
    return list(gold.values()), unmapped


def match_gold(gold: Sequence[GoldTriple], triples: Iterable[Triple]) -> list[GoldMatch]:
    triples = list(triples)
    strict = {_strict_key(t) for t in triples}
    pairs = {_pair_key(t) for t in triples}
    return [GoldMatch(g, g.strict_key in strict, g.pair_key in pairs) for g in gold]


def _rate(found: int, total: int) -> float | None:
    return found / total if total else None


def evaluate(
    triples: Iterable[Triple],
    labels: Iterable[Label],
    corpus: Mapping[str, Document],
    subset: Collection[str],
) -> dict:
    subset = set(subset)
    triples = [t for t in triples if t.source_doc_id in subset]
    labels = list(labels)
    all_gold, unmapped = gold_triples(labels, corpus)
    gold = [g for g in all_gold if g.doc_id in subset]
    matches = match_gold(gold, triples)

    gold_docs = {g.doc_id for g in gold}
    covered = {m.gold.doc_id for m in matches if m.pair}
    with_triples = {t.source_doc_id for t in triples}

    by_relation: dict[str, dict[str, int]] = defaultdict(
        lambda: {"gold": 0, "strict": 0, "pair": 0}
    )
    for m in matches:
        row = by_relation[m.gold.relation]
        row["gold"] += 1
        row["strict"] += m.strict
        row["pair"] += m.pair

    strict_found = sum(m.strict for m in matches)
    pair_found = sum(m.pair for m in matches)
    return {
        "triples": len(triples),
        "evidence_triples": sum(len(label.evidence_triples) for label in labels),
        "evidence_unmapped": unmapped,
        "gold_triples": len(gold),
        "strict_found": strict_found,
        "strict_recall": _rate(strict_found, len(gold)),
        "pair_found": pair_found,
        "pair_recall": _rate(pair_found, len(gold)),
        "gold_passages": len(gold_docs),
        "gold_passages_with_triples": len(gold_docs & with_triples),
        "gold_passages_covered": len(covered),
        "passage_coverage": _rate(len(covered), len(gold_docs)),
        "by_relation": dict(sorted(by_relation.items(), key=lambda kv: -kv[1]["gold"])),
    }


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def read_precision(path: Path) -> dict:
    """Precision from the hand-labelled precision_sample.csv (column `correct`: 1/0)."""
    correct = labelled = unlabelled = 0
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            value = (row.get("correct") or "").strip().casefold()
            if value in _YES:
                correct += 1
                labelled += 1
            elif value in _NO:
                labelled += 1
            elif value:
                raise ValueError(f"unexpected label {row['correct']!r} in {path}")
            else:
                unlabelled += 1
    low, high = wilson(correct, labelled)
    return {
        "labelled": labelled,
        "unlabelled": unlabelled,
        "correct": correct,
        "precision": _rate(correct, labelled),
        "ci95": [low, high],
    }


def missed(matches: Iterable[GoldMatch], triples: Iterable[Triple]) -> list[dict]:
    """Gold triples not found exactly, with what was extracted from their passage (error analysis)."""
    by_doc: dict[str, list[list[str]]] = defaultdict(list)
    for t in triples:
        by_doc[t.source_doc_id].append([t.subject, t.relation, t.object])
    return [
        {
            "doc_id": m.gold.doc_id,
            "gold": [m.gold.subject, m.gold.relation, m.gold.object],
            "pair_found": m.pair,
            "extracted": by_doc.get(m.gold.doc_id, []),
        }
        for m in matches
        if not m.strict
    ]


def main(
    triples_path: str,
    pack: str = "data/course_pack_v1",
    out_dir: str | None = None,
    precision_csv: str | None = None,
) -> dict:
    pack_dir = Path(pack)
    corpus = {d.doc_id: d for d in load_jsonl(str(pack_dir / "corpus.jsonl"), Document)}
    labels = load_jsonl(str(pack_dir / "labels_dev.jsonl"), Label)
    subset = (pack_dir / "kg_subset_passages.txt").read_text(encoding="utf-8").split()
    systems = {
        "extracted": load_jsonl(triples_path, Triple),
        "silver": load_jsonl(str(pack_dir / "silver_kg.jsonl"), Triple),
    }

    report = {name: evaluate(triples, labels, corpus, subset) for name, triples in systems.items()}
    if precision_csv:
        report["extracted"]["precision"] = read_precision(Path(precision_csv))

    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        gold = [g for g in gold_triples(labels, corpus)[0] if g.doc_id in set(subset)]
        ours = [t for t in systems["extracted"] if t.source_doc_id in set(subset)]
        with (out / "missed.jsonl").open("w", encoding="utf-8") as file:
            for row in missed(match_gold(gold, ours), ours):
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Score extracted triples against the dev evidence_triples (and the silver KG)."
    )
    parser.add_argument("--triples", default="runs/kg_extraction/triples.jsonl")
    parser.add_argument("--pack", default="data/course_pack_v1")
    parser.add_argument("--out", default=None, help="write eval.json and missed.jsonl here")
    parser.add_argument("--precision", default=None, help="hand-labelled precision_sample.csv")
    args = parser.parse_args()
    report = main(args.triples, args.pack, args.out, args.precision)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli()
