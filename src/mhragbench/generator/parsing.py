import ast
import json
import re
from collections.abc import Collection
from dataclasses import dataclass, field

_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
_FENCE = re.compile(r"```\w*")
_OBJECT = re.compile(r"\{[^{}]*\}")
_REFUSALS = {"unknown", "n/a", "i don't know", "not enough information", "insufficient information"}


@dataclass(frozen=True)
class ParsedResponse:
    answer: str
    cited: list[str]
    abstained: bool
    parse_ok: bool
    invalid_cited: list[str] = field(default_factory=list)


def _load(candidate: str) -> dict | None:
    no_trailing_commas = re.sub(r",\s*([}\]])", r"\1", candidate)
    for loader in (json.loads, ast.literal_eval):
        try:
            value = loader(no_trailing_commas)
        except Exception:
            continue
        if isinstance(value, dict):
            return value
    return None


def _find_reply(text: str) -> dict | None:
    for candidate in reversed(_OBJECT.findall(text)):
        obj = _load(candidate)
        if obj is not None and "answer" in obj:
            return obj
    return None


def _first_line(text: str) -> str:
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if line.startswith("{"):  # a broken or truncated object is not an answer
        return ""
    return re.sub(r"^answer:\s*", "", line, flags=re.IGNORECASE)


def parse_cited_response(raw: str | None, allowed_ids: Collection[str]) -> ParsedResponse:
    text = _THINK.sub("", raw or "")
    text = text.rsplit("</think>", 1)[-1]
    text = _FENCE.sub("", text)

    obj = _find_reply(text)
    parse_ok = obj is not None
    if obj is None:
        obj = {"answer": _first_line(text)}

    answer = str(obj.get("answer") or "").strip()
    abstained = str(obj.get("abstained", "")).lower() in ("true", "yes", "1")

    cited = obj.get("cited") or []
    if isinstance(cited, str):
        cited = cited.split(",")
    if not isinstance(cited, list):
        cited = []
    ids = list(dict.fromkeys(str(c).strip(" []'\"") for c in cited))
    valid = [i for i in ids if i in allowed_ids]
    invalid = [i for i in ids if i not in allowed_ids]

    if abstained or not answer or answer.lower().rstrip(".") in _REFUSALS:
        return ParsedResponse("", [], True, parse_ok, invalid)
    return ParsedResponse(answer, valid, False, parse_ok, invalid)
