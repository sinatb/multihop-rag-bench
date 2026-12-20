import ast
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from mhragbench.data.base import Document
from mhragbench.kg.base import Triple
from mhragbench.kg.normalize import normalize_entity
from mhragbench.retriever.tokenizer import Tokenizer

RELATIONS: tuple[str, ...] = (
    "director",
    "date of birth",
    "father",
    "date of death",
    "country of citizenship",
    "publication date",
    "place of birth",
    "spouse",
    "place of death",
    "mother",
    "country of origin",
    "country",
    "composer",
    "performer",
    "inception",
    "child",
    "employer",
    "cause of death",
    "educated at",
    "publisher",
    "founded by",
    "place of burial",
    "has part",
    "creator",
    "award received",
)
_RELATION_SET = frozenset(RELATIONS)

REASONS: tuple[str, ...] = ("shape", "empty", "relation", "duplicate", "ungrounded")

RETRY_NOTE = (
    "Your previous reply was not a valid JSON list. Reply again with only the JSON list of "
    '["subject", "relation", "object"] triples, or [] if the passage states none of the '
    "listed relations. No other text."
)

_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
_FENCE = re.compile(r"```\w*")
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_STRING = r'"(?:[^"\\]|\\.)*"'
_TRIPLE_ARRAY = re.compile(rf"\[\s*{_STRING}\s*,\s*{_STRING}\s*,\s*{_STRING}\s*\]")
_FIELDS = ("subject", "relation", "object")
_TOKENIZER = Tokenizer()


class Client(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class RawRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    doc_id: str
    outputs: list[str]


@dataclass(frozen=True)
class Rejected:
    item: Any
    reason: str
    source_doc_id: str


@dataclass(frozen=True)
class PassageTriples:
    doc_id: str
    parsed: bool
    retried: bool
    kept: list[Triple] = field(default_factory=list)
    rejected: list[Rejected] = field(default_factory=list)


def build_messages(template: str, doc: Document) -> tuple[str, str]:
    relation_lines = "\n".join(f"- {relation}" for relation in RELATIONS)
    system = template.replace("{relations}", relation_lines)
    user = f"Title: {doc.title}\nPassage: {doc.text}"
    return system, user


def _load(candidate: str) -> Any:
    candidate = _TRAILING_COMMA.sub(r"\1", candidate)
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(candidate)
        except Exception:
            continue
    return None


def parse_triples(raw: str | None) -> list | None:
    text = _THINK.sub("", raw or "")
    text = _FENCE.sub("", text)

    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        value = _load(text[start : end + 1])
        if isinstance(value, dict):  # {"triples": [...]}
            value = value.get("triples")
        if isinstance(value, list):
            return value

    salvaged = [json.loads(match) for match in _TRIPLE_ARRAY.findall(text)]
    return salvaged or None


def _clean(value: str) -> str:
    return " ".join(value.split())


def _canonical_relation(relation: str) -> str:
    return " ".join(relation.casefold().replace("_", " ").split())


def _fields(item: Any) -> list[str] | None:
    if isinstance(item, dict):
        values = [item.get(key) for key in _FIELDS]
    elif isinstance(item, list):
        values = item
    else:
        return None
    if len(values) != 3 or not all(isinstance(value, str) for value in values):
        return None
    return values


def validate(items: list, doc_id: str) -> tuple[list[Triple], list[Rejected]]:
    kept: list[Triple] = []
    rejected: list[Rejected] = []
    seen: set[tuple[str, str, str]] = set()

    for item in items:
        values = _fields(item)
        if values is None:
            rejected.append(Rejected(item, "shape", doc_id))
            continue

        subject, relation, obj = (_clean(value) for value in values)
        if not (subject and relation and obj):
            rejected.append(Rejected(item, "empty", doc_id))
            continue

        relation = _canonical_relation(relation)
        if relation not in _RELATION_SET:
            rejected.append(Rejected(item, "relation", doc_id))
            continue

        key = (subject, relation, obj)
        if key in seen:
            rejected.append(Rejected(item, "duplicate", doc_id))
            continue

        seen.add(key)
        kept.append(Triple(subject=subject, relation=relation, object=obj, source_doc_id=doc_id))

    return kept, rejected


def is_grounded(triple: Triple, text: str) -> bool:
    obj = normalize_entity(triple.object)
    if not obj:
        return False
    passage = " ".join(_TOKENIZER.tokenize(text))
    return f" {obj} " in f" {passage} "


def extract_passage(client: Client, template: str, doc: Document) -> RawRecord:
    system, user = build_messages(template, doc)
    outputs = [client.complete(system, user)]
    if parse_triples(outputs[0]) is None:
        outputs.append(client.complete(system, user + "\n\n" + RETRY_NOTE))
    return RawRecord(doc_id=doc.doc_id, outputs=outputs)


def read_raw(raw_path: Path) -> dict[str, RawRecord]:
    records: dict[str, RawRecord] = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = RawRecord.model_validate_json(line)
                records[record.doc_id] = record
    return records


def run_extraction(
    client: Client, template: str, docs: Sequence[Document], raw_path: Path
) -> list[RawRecord]:
    raw_path = Path(raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_raw(raw_path)

    with raw_path.open("a", encoding="utf-8") as file:
        for doc in docs:
            if doc.doc_id in done:
                continue
            record = extract_passage(client, template, doc)
            file.write(record.model_dump_json() + "\n")
            file.flush()  # on disk now, in case the session dies before the next passage
            done[doc.doc_id] = record

    return [done[doc.doc_id] for doc in docs]


def process_record(record: RawRecord, doc: Document) -> PassageTriples:
    if record.doc_id != doc.doc_id:
        raise ValueError(f"record {record.doc_id} does not belong to passage {doc.doc_id}")

    retried = len(record.outputs) > 1
    # the first reply that parses: the retry is only there when the first one did not
    items = next(
        (parsed for parsed in map(parse_triples, record.outputs) if parsed is not None), None
    )
    if items is None:
        return PassageTriples(doc_id=doc.doc_id, parsed=False, retried=retried)

    valid, rejected = validate(items, doc.doc_id)
    kept = []
    for triple in valid:
        if is_grounded(triple, doc.text):
            kept.append(triple)
        else:
            item = [triple.subject, triple.relation, triple.object]
            rejected.append(Rejected(item, "ungrounded", doc.doc_id))

    return PassageTriples(
        doc_id=doc.doc_id, parsed=True, retried=retried, kept=kept, rejected=rejected
    )


def summarize(results: Sequence[PassageTriples]) -> dict:
    reasons = Counter(rejected.reason for result in results for rejected in result.rejected)
    kept = sum(len(result.kept) for result in results)
    return {
        "passages": len(results),
        "invalid_first_try": sum(result.retried for result in results),
        "invalid_after_retry": sum(not result.parsed for result in results),
        "parsed_items": kept + sum(reasons.values()),
        "rejected": {reason: reasons.get(reason, 0) for reason in REASONS},
        "valid_before_filter": kept + reasons.get("ungrounded", 0),
        "kept_after_filter": kept,
    }


def write_outputs(results: Sequence[PassageTriples], out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "triples.jsonl").open("w", encoding="utf-8") as file:
        for result in results:
            for triple in result.kept:
                file.write(json.dumps(triple.model_dump(), ensure_ascii=False) + "\n")

    with (out_dir / "rejected.jsonl").open("w", encoding="utf-8") as file:
        for result in results:
            for rejected in result.rejected:
                row = {
                    "source_doc_id": rejected.source_doc_id,
                    "reason": rejected.reason,
                    "item": rejected.item,
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = summarize(results)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats
