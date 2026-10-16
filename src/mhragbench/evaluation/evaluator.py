import math

from mhragbench.data.loader import load_jsonl
from mhragbench.data.schema import Answer, Label
from mhragbench.evaluation.base import EvaluationResult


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
            )
        return self.result_map
