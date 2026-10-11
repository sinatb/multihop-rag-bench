import json
from typing import Generic, TypeVar

from pydantic import BaseModel
from schema import Document

T = TypeVar("T", bound=BaseModel)

def load_jsonl(path: str, model: type[T]) -> list[T]:
    """
    Given a path to a JSONL file and a pydantic model class, load the file and return a list of model instances.
    """
    records: list[T] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            record = model(**data)
            records.append(record)
    return records

def write_jsonl(path: str, records: list[T]) -> None:
    """
    Write a list of pydantic model instances to a JSONL file at the given path.
    """
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            data = record.model_dump()
            line = json.dumps(data, ensure_ascii=False)
            f.write(line + "\n")

class BaseIndex(Generic[T]):

    def __init__(self, items : list[T]):
        self.items = items
        self.item_ids = [item.key for item in self.items]
        self._index = {item.key : i for i, item in enumerate(self.items)}
        if len(self._index) != len(self.items):
            raise ValueError("duplicate key in Index")
    
    def __len__(self):
        return len(self.items)

    def __getitem__(self, item_id: str) -> T:
        return self.items[self._index[item_id]]

    def row(self, item_id: str) -> int:
        return self._index[item_id]
