from typing import Any

from pydantic import BaseModel


class EvaluationResult(BaseModel):
    k: int
    recall: float = 0.0
    hit_all: float = 0.0
    mrr: float = 0.0
    dcg: float = 0.0
    ndcg: float = 0.0
    em: float = 0.0

    def metrics(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in type(self).model_fields if name != "k"}

    def __add__(self, other: Any) -> "EvaluationResult":
        if not isinstance(other, EvaluationResult):
            return NotImplemented
        if self.k != other.k:
            raise ValueError("Can't add 2 results with different k value")
        other_metrics = other.metrics()
        return EvaluationResult(
            k=self.k,
            **{name: value + other_metrics[name] for name, value in self.metrics().items()},
        )

    def __truediv__(self, n: float) -> "EvaluationResult":
        return EvaluationResult(
            k=self.k, **{name: value / n for name, value in self.metrics().items()}
        )
