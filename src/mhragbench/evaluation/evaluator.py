import math
import re
import string

from mhragbench.data.base import Answer, Label
from mhragbench.data.loader import load_jsonl
from mhragbench.evaluation.base import EvaluationResult


def normalize(text: str) -> str:
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


class Evaluator:
    def __init__(
        self,
        answers: list[Answer],
        k: int = 5,
        gold_path: str = "data/course_pack_v1/labels_dev.jsonl",
    ):
        self.k = k
        self.answer_map = {ans.qid: ans for ans in answers}
        self.gold_answers = load_jsonl(gold_path, Label)
        self.gold_answers_map = {g_ans.qid: g_ans for g_ans in self.gold_answers}
        self.result_map: dict[str, EvaluationResult] = {}

    def _calculate_recall(self, ans: Answer, gold_answer: Label) -> float:
        gold = set(gold_answer.gold_doc_ids)
        if not gold:
            return 0.0
        return len(gold & set(ans.retrieved[: self.k])) / len(gold)

    def _calculate_hitall(self, ans: Answer, gold_answer: Label) -> float:
        return float(set(gold_answer.gold_doc_ids) <= set(ans.retrieved[: self.k]))

    def _calculate_mrr(self, ans: Answer, gold_answer: Label) -> float:
        gold = set(gold_answer.gold_doc_ids)
        for rank, doc_id in enumerate(ans.retrieved, 1):
            if doc_id in gold:
                return 1 / rank
        return 0.0

    def _calculate_dcg(self, ans: Answer, gold_answer: Label) -> float:
        gold = set(gold_answer.gold_doc_ids)
        return sum(
            1 / math.log2(rank + 1)
            for rank, doc_id in enumerate(ans.retrieved[: self.k], 1)
            if doc_id in gold
        )

    def _calculate_ndcg(self, ans: Answer, gold_answer: Label) -> float:
        ideal_hits = min(len(gold_answer.gold_doc_ids), self.k)
        idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        if idcg == 0:
            return 0.0
        return self._calculate_dcg(ans, gold_answer) / idcg

    def _check_answer(self, ans: Answer, gold_answer: Label) -> float:
        if ans.abstained or not ans.answer:
            return 0.0
        prediction = normalize(ans.answer)
        golds = [gold_answer.answer, *gold_answer.aliases]
        return float(any(prediction == normalize(gold) for gold in golds))

    def evaluate(self) -> dict[str, EvaluationResult]:
        for qid, ans in self.answer_map.items():
            gold_answer = self.gold_answers_map.get(qid)
            if gold_answer is None:
                continue
            self.result_map[qid] = EvaluationResult(
                k=self.k,
                recall=self._calculate_recall(ans, gold_answer),
                hit_all=self._calculate_hitall(ans, gold_answer),
                mrr=self._calculate_mrr(ans, gold_answer),
                dcg=self._calculate_dcg(ans, gold_answer),
                ndcg=self._calculate_ndcg(ans, gold_answer),
                em=self._check_answer(ans, gold_answer),
            )
        return self.result_map

    def summary(self) -> EvaluationResult:
        if not self.result_map:
            raise ValueError("no results to summarise; call evaluate() first")
        total = EvaluationResult(k=self.k)
        for res in self.result_map.values():
            total += res
        return total / len(self.result_map)

    def type_summary(self, qtype: str) -> EvaluationResult:
        if not self.result_map:
            raise ValueError("no results to summarise; call evaluate() first")
        group = [
            res for qid, res in self.result_map.items() if self.gold_answers_map[qid].type == qtype
        ]
        if not group:
            raise ValueError(f"no evaluated questions of type {qtype!r}")
        total = EvaluationResult(k=self.k)
        for res in group:
            total += res
        return total / len(group)
