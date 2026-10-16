"""Tests for the evaluation layer: EvaluationResult arithmetic and the Evaluator metrics.

Metric values are worked out by hand on tiny label files. The `pack` test at the end checks
that the Evaluator agrees with the course scorer (starter/starter/score.py) on the real dev labels.
"""

import importlib.util
import math
import random
from pathlib import Path

import pytest

from mhragbench.data.loader import load_jsonl, write_jsonl
from mhragbench.data.schema import Answer, Document, Label
from mhragbench.evaluation.base import EvaluationResult
from mhragbench.evaluation.evaluator import Evaluator, normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK = REPO_ROOT / "data" / "course_pack_v1"
SCORE_PY = REPO_ROOT / "starter" / "starter" / "score.py"

LABELS = [
    Label(qid="q1", answer="The Beatles", aliases=["Beatles"], gold_doc_ids=["d1", "d2"], type="t"),
    Label(qid="q2", answer="no", gold_doc_ids=["d3"], type="t"),
]
# q1: gold docs at ranks 2 and 4
ANSWER_Q1 = Answer(qid="q1", answer="beatles", retrieved=["x", "d1", "y", "d2", "z"])
# q2: gold doc never retrieved
ANSWER_Q2 = Answer(qid="q2", answer="yes", retrieved=["x", "y"])


def disc(rank: int) -> float:
    return 1 / math.log2(rank + 1)


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def gold_path(tmp_path: Path) -> str:
    path = tmp_path / "labels.jsonl"
    write_jsonl(str(path), LABELS)
    return str(path)


def make_evaluator(gold_path: str, answers: list[Answer], k: int = 5) -> Evaluator:
    return Evaluator(answers, k=k, gold_path=gold_path)


def evaluate_one(gold_path: str, answer: Answer, k: int = 5) -> EvaluationResult:
    return make_evaluator(gold_path, [answer], k).evaluate()[answer.qid]


# --------------------------------------------------------------------------- EvaluationResult


def test_result_metrics_default_to_zero():
    assert set(EvaluationResult(k=5).metrics().values()) == {0.0}


def test_result_metrics_excludes_k():
    assert "k" not in EvaluationResult(k=5).metrics()


def test_result_add_sums_every_metric():
    a = EvaluationResult(k=5, recall=0.5, hit_all=1, mrr=0.25, dcg=1, ndcg=0.5, em=1)
    b = EvaluationResult(k=5, recall=0.25, hit_all=0, mrr=0.5, dcg=2, ndcg=0.25, em=0)
    assert a + b == EvaluationResult(k=5, recall=0.75, hit_all=1, mrr=0.75, dcg=3, ndcg=0.75, em=1)


def test_result_add_rejects_different_k():
    with pytest.raises(ValueError):
        EvaluationResult(k=5) + EvaluationResult(k=10)


def test_result_add_rejects_other_types():
    with pytest.raises(TypeError):
        EvaluationResult(k=5) + 1


def test_result_divide_keeps_k():
    result = EvaluationResult(k=5, recall=1, em=0.5) / 2
    assert result == EvaluationResult(k=5, recall=0.5, em=0.25)


# --------------------------------------------------------------------------- retrieval metrics


@pytest.mark.parametrize(
    ("k", "recall", "hit_all"),
    [(1, 0.0, 0.0), (2, 0.5, 0.0), (3, 0.5, 0.0), (4, 1.0, 1.0), (10, 1.0, 1.0)],
)
def test_recall_and_hit_all_use_top_k(gold_path, k, recall, hit_all):
    result = evaluate_one(gold_path, ANSWER_Q1, k)
    assert result.recall == recall
    assert result.hit_all == hit_all


def test_mrr_uses_first_gold_rank_regardless_of_k(gold_path):
    assert evaluate_one(gold_path, ANSWER_Q1, k=1).mrr == 0.5


def test_metrics_are_zero_when_no_gold_retrieved(gold_path):
    result = evaluate_one(gold_path, ANSWER_Q2)
    assert (result.recall, result.hit_all, result.mrr, result.dcg, result.ndcg) == (0, 0, 0, 0, 0)


def test_metrics_are_zero_for_closed_book(gold_path):
    result = evaluate_one(gold_path, Answer(qid="q1", answer="beatles", retrieved=[]))
    assert (result.recall, result.hit_all, result.mrr, result.dcg, result.ndcg) == (0, 0, 0, 0, 0)


def test_dcg_and_ndcg_at_5(gold_path):
    result = evaluate_one(gold_path, ANSWER_Q1, k=5)
    assert result.dcg == pytest.approx(disc(2) + disc(4))
    assert result.ndcg == pytest.approx((disc(2) + disc(4)) / (disc(1) + disc(2)))


def test_dcg_and_ndcg_at_2_only_count_top_2(gold_path):
    result = evaluate_one(gold_path, ANSWER_Q1, k=2)
    assert result.dcg == pytest.approx(disc(2))
    assert result.ndcg == pytest.approx(disc(2) / (disc(1) + disc(2)))


def test_ndcg_is_one_for_perfect_ranking(gold_path):
    answer = Answer(qid="q1", answer="", retrieved=["d2", "d1", "x"])
    assert evaluate_one(gold_path, answer).ndcg == pytest.approx(1.0)


def test_ndcg_ideal_is_capped_at_k(gold_path):
    # one slot, one gold doc in it: perfect at k=1 even though there are two gold docs
    answer = Answer(qid="q1", answer="", retrieved=["d1"])
    assert evaluate_one(gold_path, answer, k=1).ndcg == pytest.approx(1.0)


# --------------------------------------------------------------------------- answer check


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Beatles!", "beatles"),
        ("  an   apple ", "apple"),
        ("U.S.A.", "usa"),
        ("Theatre", "theatre"),
    ],
)
def test_normalize(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("The Beatles", 1.0),
        ("the beatles.", 1.0),
        ("Beatles", 1.0),  # alias
        ("beatles band", 0.0),
        ("Beat", 0.0),  # a substring is not a match
        ("", 0.0),
    ],
)
def test_check_answer(gold_path, prediction, expected):
    answer = Answer(qid="q1", answer=prediction, retrieved=[])
    assert evaluate_one(gold_path, answer).em == expected


def test_check_answer_yes_no(gold_path):
    assert evaluate_one(gold_path, Answer(qid="q2", answer="No", retrieved=[])).em == 1.0
    assert evaluate_one(gold_path, Answer(qid="q2", answer="nobody", retrieved=[])).em == 0.0


def test_check_answer_abstained_is_wrong(gold_path):
    answer = Answer(qid="q1", answer="The Beatles", retrieved=[], abstained=True)
    assert evaluate_one(gold_path, answer).em == 0.0


# --------------------------------------------------------------------------- evaluate / summary


def test_evaluate_skips_questions_without_gold(gold_path):
    unknown = Answer(qid="q99", answer="x", retrieved=[])
    results = make_evaluator(gold_path, [ANSWER_Q1, unknown]).evaluate()
    assert set(results) == {"q1"}


def test_evaluate_ignores_gold_without_answer(gold_path):
    assert set(make_evaluator(gold_path, [ANSWER_Q2]).evaluate()) == {"q2"}


def test_evaluate_fills_result_map(gold_path):
    evaluator = make_evaluator(gold_path, [ANSWER_Q1, ANSWER_Q2], k=3)
    results = evaluator.evaluate()
    assert results is evaluator.result_map
    assert all(res.k == 3 for res in results.values())


def test_summary_is_mean_over_questions(gold_path):
    evaluator = make_evaluator(gold_path, [ANSWER_Q1, ANSWER_Q2], k=5)
    results = evaluator.evaluate()
    summary = evaluator.summary()
    assert summary.k == 5
    for name, value in summary.metrics().items():
        assert value == pytest.approx(
            (getattr(results["q1"], name) + getattr(results["q2"], name)) / 2
        )
    assert summary.recall == 0.5
    assert summary.em == 0.5


def test_summary_before_evaluate_raises(gold_path):
    with pytest.raises(ValueError):
        make_evaluator(gold_path, [ANSWER_Q1]).summary()


# --------------------------------------------------------------------------- agreement with score.py


@pytest.mark.pack
@pytest.mark.skipif(not SCORE_PY.exists(), reason="starter scorer not present")
def test_matches_course_scorer_on_dev_labels():
    spec = importlib.util.spec_from_file_location("score", SCORE_PY)
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)

    labels = load_jsonl(str(PACK / "labels_dev.jsonl"), Label)
    doc_ids = [d.doc_id for d in load_jsonl(str(PACK / "corpus.jsonl"), Document)]
    rng = random.Random(0)
    answers = []
    for lab in labels:
        pool = list(dict.fromkeys(rng.sample(doc_ids, 8) + lab.gold_doc_ids))
        rng.shuffle(pool)
        text = rng.choice([lab.answer, lab.answer.upper(), "yes", ""])
        answers.append(Answer(qid=lab.qid, answer=text, retrieved=pool))

    labels_by_qid = {lab.qid: lab.model_dump() for lab in labels}
    reference = {
        a.qid: score.per_question(a.model_dump(exclude_none=True), labels_by_qid[a.qid])
        for a in answers
    }
    for k in score.KS:
        results = Evaluator(answers, k=k, gold_path=str(PACK / "labels_dev.jsonl")).evaluate()
        for qid, res in results.items():
            ref = reference[qid]
            assert res.recall == pytest.approx(ref[f"recall@{k}"])
            assert res.hit_all == ref[f"hitall@{k}"]
            assert res.mrr == pytest.approx(ref["mrr"])
            assert res.em == ref["em"]
            if k == 10:
                assert res.ndcg == pytest.approx(ref["ndcg@10"])
