from dataclasses import dataclass, field
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    key_field: ClassVar[str]

    @property
    def key(self) -> str:
        return getattr(self, self.key_field)


class Question(Record):
    key_field: ClassVar[str] = "qid"
    qid: str
    question: str
    type: str


class Document(Record):
    key_field: ClassVar[str] = "doc_id"
    doc_id: str
    title: str
    text: str
    sentences: list[str]


class Label(Record):
    key_field: ClassVar[str] = "qid"
    qid: str
    answer: str
    aliases: list[str] = []
    gold_doc_ids: list[str]
    gold_sentences: list[tuple[str, int]] = []
    evidence_triples: list[tuple[str, str, str]] = []
    type: str


@dataclass(frozen=True)
class AnswerDebug:
    kept: list[str]
    n_tokens: int
    raw_response: str
    parse_ok: bool | None = None
    invalid_cited: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    seeds: list[str] = field(default_factory=list)


class Answer(Record):
    key_field: ClassVar[str] = "qid"
    qid: str
    answer: str
    retrieved: list[str]
    cited: list[str] | None = None
    abstained: bool | None = None
    debug: AnswerDebug | None = Field(default=None, exclude=True)

    @field_validator("retrieved")
    @classmethod
    def no_duplicates(cls, v: list[str]) -> list[str]:
        if len(v) != len(set(v)):
            raise ValueError("retrieved contains duplicate doc ids")
        return v
