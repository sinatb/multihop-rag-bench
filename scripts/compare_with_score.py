"""Show the course scorer (score.py) and mhragbench's Evaluator side by side on one predictions file.

    python scripts/compare_with_score.py runs/dense/predictions.jsonl
    python scripts/compare_with_score.py --demo            # synthetic predictions on the dev labels

For every metric both implement, prints the mean from each, their difference, and how many
questions disagree (per-question difference above --tol).
"""

import argparse
import importlib.util
import random
import sys
from pathlib import Path

from mhragbench.data.loader import load_jsonl
from mhragbench.data.schema import Answer, Document, Label
from mhragbench.evaluation.evaluator import Evaluator

REPO_ROOT = Path(__file__).resolve().parents[1]
SCORE_PY = REPO_ROOT / "starter" / "starter" / "score.py"
PACK = REPO_ROOT / "data" / "course_pack_v1"


def load_score_module():
    spec = importlib.util.spec_from_file_location("score", SCORE_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def demo_answers(labels: list[Label], corpus_path: Path, seed: int = 0) -> list[Answer]:
    """Random rankings with the gold docs mixed in, and a mix of right and wrong answers."""
    doc_ids = [d.doc_id for d in load_jsonl(str(corpus_path), Document)]
    rng = random.Random(seed)
    answers = []
    for lab in labels:
        pool = list(dict.fromkeys(rng.sample(doc_ids, 10) + lab.gold_doc_ids))
        rng.shuffle(pool)
        text = rng.choice([lab.answer, f"The {lab.answer}.", "yes", "no", ""])
        answers.append(Answer(qid=lab.qid, answer=text, retrieved=pool))
    return answers


def metric_rows(ks: tuple[int, ...]) -> list[tuple[str, int, str]]:
    """(score.py name, k to run the Evaluator at, Evaluator field) for every shared metric."""
    rows = [(f"recall@{k}", k, "recall") for k in ks]
    rows += [(f"hitall@{k}", k, "hit_all") for k in ks]
    # score.py only reports nDCG at 10; MRR and EM do not depend on k
    rows += [("ndcg@10", 10, "ndcg"), ("mrr", 10, "mrr"), ("em", 10, "em")]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("predictions", nargs="?", help="predictions.jsonl to score")
    ap.add_argument("--labels", default=str(PACK / "labels_dev.jsonl"))
    ap.add_argument("--demo", action="store_true", help="use synthetic predictions instead")
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()
    if bool(a.predictions) == a.demo:
        ap.error("give a predictions file or --demo, not both")

    score = load_score_module()
    labels = load_jsonl(a.labels, Label)
    answers = (
        demo_answers(labels, PACK / "corpus.jsonl") if a.demo else load_jsonl(a.predictions, Answer)
    )
    labels_by_qid = {lab.qid: lab.model_dump() for lab in labels}
    answers = [ans for ans in answers if ans.qid in labels_by_qid]
    if not answers:
        sys.exit("no predictions match a qid in the labels file")

    reference = {
        ans.qid: score.per_question(ans.model_dump(exclude_none=True), labels_by_qid[ans.qid])
        for ans in answers
    }
    print(f"{len(answers)} questions  |  predictions: {'demo' if a.demo else a.predictions}")
    print(f"\n{'metric':<12}{'score.py':>12}{'Evaluator':>12}{'diff':>12}{'disagree':>10}")
    print("-" * 58)

    evaluators = {}
    for k in sorted({*score.KS, 10}):
        evaluators[k] = Evaluator(answers, k=k, gold_path=a.labels)
        evaluators[k].evaluate()

    all_agree = True
    for ref_name, k, field in metric_rows(score.KS):
        results = evaluators[k].result_map
        ref_mean = sum(reference[q][ref_name] for q in results) / len(results)
        ours = getattr(evaluators[k].summary(), field)
        disagree = sum(
            abs(getattr(res, field) - reference[q][ref_name]) > a.tol for q, res in results.items()
        )
        all_agree &= disagree == 0
        print(
            f"{ref_name:<12}{ref_mean:>12.4f}{ours:>12.4f}{ours - ref_mean:>+12.2e}{disagree:>10}"
        )

    print("\nall metrics agree on every question" if all_agree else "\nMISMATCH: see 'disagree'")
    sys.exit(0 if all_agree else 1)


if __name__ == "__main__":
    main()
