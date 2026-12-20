from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict


class Triple(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    subject: str
    relation: str
    object: str
    source_doc_id: str


@dataclass(frozen=True)
class Fact:
    triple: Triple
    hop_n: int
