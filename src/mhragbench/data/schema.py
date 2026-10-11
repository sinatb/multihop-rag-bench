from typing import Any
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

class Question(Record):
    qid : str
    question : str
    type : str

class Document(Record):
    doc_id : str
    title : str
    text : str
    sentences : list[str]

class Label(Record):
    qid: str
    answer: str
    aliases: list[str] = []
    gold_doc_ids: list[str]
    gold_sentences: list[Any] = []     
    evidence_triples: list[Any] = []   
    type: str

class Answer(Record):
    qid: str
    answer: str                         
    retrieved: list[str]                
    cited: list[str] | None = None
    abstained: bool | None = None

    @field_validator("retrieved")
    @classmethod
    def no_duplicates(cls, v: list[str]) -> list[str]:
        if len(v) != len(set(v)):
            raise ValueError("retrieved contains duplicate doc ids")
        return v
