from pydantic import BaseModel


class EvaluationResult(BaseModel):
    k: int
    recall: float
    hit_all: float
    mrr: float
    dcg: float
    ndcg: float
