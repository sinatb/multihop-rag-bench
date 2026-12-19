"""Tests for mhragbench/kg/extraction.py: extracting triples from passages with the LLM
(core mechanism A).

These tests are written before the code (TDD). They pin down this API:

    RELATIONS: tuple[str, ...]
        # the fixed relation schema: the 25 relations of the dev evidence_triples
    REASONS = ("shape", "empty", "relation", "duplicate", "ungrounded")
        # why a triple was rejected
    RETRY_NOTE: str
        # appended to the user message when the first reply had no JSON list

    def build_messages(template: str, doc: Document) -> tuple[str, str]
        # (system, user) for client.complete
    def parse_triples(raw: str | None) -> list | None
        # the JSON list the model wrote, items untouched; None when there is none
    def validate(items: list, doc_id: str) -> tuple[list[Triple], list[Rejected]]
    def is_grounded(triple: Triple, text: str) -> bool

    class RawRecord(BaseModel)            # one line of raw.jsonl
        doc_id: str
        outputs: list[str]                # 1 reply, or 2 when it retried

    def extract_passage(client, template: str, doc: Document) -> RawRecord   # calls the LLM
    def process_record(record: RawRecord, doc: Document) -> PassageTriples   # no LLM
        # PassageTriples has: doc_id, parsed, retried, kept: list[Triple],
        # rejected: list[Rejected]; a Rejected has: item, reason, source_doc_id
    def summarize(results: Sequence[PassageTriples]) -> dict
    def run_extraction(client, template: str, docs: Sequence[Document],
                       raw_path: Path) -> list[RawRecord]
    def write_outputs(results: Sequence[PassageTriples], out_dir: Path) -> dict

The split: `extract_passage`/`run_extraction` are the only parts that call the model (on
Kaggle) and they save the raw replies. Everything else runs on those saved replies, so it can
be rerun and changed locally without a GPU.

Messages (`build_messages`):
- system: the template with the placeholder `{relations}` replaced by the schema, one
  relation per line as `- director`. Use str.replace, not str.format: the template shows
  the JSON format, so it contains braces.
- user: `Title: <title>\\nPassage: <text>`.

Parsing (`parse_triples`), tolerant of what the model wraps around its answer:
- `<think>...</think>` blocks are removed first, including one that is never closed; code
  fences (```json) are removed too.
- Then the text from the first `[` to the last `]` is loaded as JSON (Python literal syntax
  and trailing commas are accepted, as in generator/parsing.py). `{"triples": [...]}` also
  counts.
- If that fails (a reply cut off by max_new_tokens, or other brackets in the prose), every
  complete `["...", "...", "..."]` array of three double-quoted strings is salvaged.
- `[]` is a valid reply (the passage has no facts), so it returns `[]`. `None` means no list
  was found at all; only then does the extractor retry.

Checking (`validate`), item by item, in this order. The first rule that fails is the reason:
- shape: the item is a list of exactly 3 strings, or a dict with string values under the
  keys "subject", "relation" and "object". Anything else (numbers too) is rejected.
- empty: each field, after stripping and collapsing whitespace, is non-empty.
- relation: after casefolding, turning "_" into spaces and collapsing whitespace, the
  relation is in RELATIONS. The Triple stores that canonical name.
- duplicate: the same (subject, relation, object), after this cleaning, as an earlier item
  of the same passage.
Kept triples keep the model's order and get `source_doc_id=doc_id`. A Rejected keeps the
item exactly as the model wrote it.

Groundedness (`is_grounded`): `normalize_entity(object)` must occur in the passage text
tokenized the same way (`" ".join(Tokenizer().tokenize(text))`), as whole tokens. An object
that normalizes to nothing is not grounded. Only the object is checked (that is what the
assignment asks for); `process_record` checks it against `doc.text`.

Retry (`extract_passage`): at temperature 0 the same prompt gives the same reply, so the retry
sends the same system message and `user + "\\n\\n" + RETRY_NOTE`. At most one retry.

Processing (`process_record`): uses the first output that parses (the retry when the first
did not); `parsed` is False when none did, and then there are no triples. Valid triples
that are not grounded move to `rejected` with reason "ungrounded".

Stats (`summarize`) keys: passages, invalid_first_try, invalid_after_retry, parsed_items,
rejected (a count for every reason in REASONS, zeros included), valid_before_filter,
kept_after_filter.

Running (`run_extraction`): appends one RawRecord per line to raw_path as soon as each
passage is done, skips passages already in the file (to resume after Kaggle drops the
session) and returns one record per doc, in doc order.

Outputs (`write_outputs`): triples.jsonl (the silver KG format, so `load_jsonl(..., Triple)`
reads it), rejected.jsonl (rows {"source_doc_id", "reason", "item"}) and stats.json (the
summary, which it also returns).
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from mhragbench.data.base import Document, Label
from mhragbench.data.loader import load_jsonl
from mhragbench.kg.base import Triple
from mhragbench.kg.extraction import (
    REASONS,
    RELATIONS,
    RETRY_NOTE,
    RawRecord,
    build_messages,
    extract_passage,
    is_grounded,
    parse_triples,
    process_record,
    run_extraction,
    summarize,
    validate,
    write_outputs,
)

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data" / "course_pack_v1"

TEXT = (
    "Escape from L.A. is a 1996 American action film directed by John Carpenter. "
    "It was released on August 9, 1996 by Paramount Pictures."
)
DOC = Document(
    doc_id="p01066",
    title="Escape from L.A.",
    text=TEXT,
    sentences=[
        "Escape from L.A. is a 1996 American action film directed by John Carpenter.",
        "It was released on August 9, 1996 by Paramount Pictures.",
    ],
)
OTHER = Document(
    doc_id="p01750",
    title="John Carpenter",
    text="John Carpenter (born January 16, 1948) is an American filmmaker.",
    sentences=["John Carpenter (born January 16, 1948) is an American filmmaker."],
)
TEMPLATE = 'Reply with [["subject", "relation", "object"], ...].\nRelations:\n{relations}\n'

GOOD = (
    '[["Escape from L.A.", "director", "John Carpenter"], '
    '["Escape from L.A.", "publication date", "August 9, 1996"]]'
)
# one grounded, one ungrounded (date written differently), one off-schema, one duplicate
MIXED = (
    '[["Escape from L.A.", "director", "John Carpenter"], '
    '["Escape from L.A.", "publication date", "9 August 1996"], '
    '["Escape from L.A.", "distributor", "Paramount Pictures"], '
    '["Escape from L.A.", "director", "John Carpenter"]]'
)
BAD = "Sorry, I cannot do that."


class FakeClient:
    """Replies with the scripted responses in order; records every call."""

    def __init__(self, responses: Sequence[str | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        response = self.responses[len(self.calls) - 1]
        if isinstance(response, Exception):
            raise response
        return response


def triple(subject: str, relation: str, obj: str, doc: str = "p01066") -> Triple:
    return Triple(subject=subject, relation=relation, object=obj, source_doc_id=doc)


# --------------------------------------------------------------------------- RELATIONS


@pytest.mark.skipif(not (PACK / "labels_dev.jsonl").exists(), reason="course pack missing")
def test_relations_are_the_dev_evidence_relations() -> None:
    labels = load_jsonl(str(PACK / "labels_dev.jsonl"), Label)
    evidence = {relation for label in labels for _, relation, _ in label.evidence_triples}
    assert set(RELATIONS) == evidence
    assert len(RELATIONS) == 25


def test_relations_are_clean_and_unique() -> None:
    assert len(set(RELATIONS)) == len(RELATIONS)
    for relation in RELATIONS:
        assert relation == " ".join(relation.split()).casefold()
        assert "_" not in relation


def test_reasons() -> None:
    assert REASONS == ("shape", "empty", "relation", "duplicate", "ungrounded")


# --------------------------------------------------------------------------- build_messages


def test_system_lists_every_relation() -> None:
    system, _ = build_messages(TEMPLATE, DOC)
    for relation in RELATIONS:
        assert f"- {relation}\n" in system + "\n"
    assert "{relations}" not in system


def test_system_keeps_the_braces_of_the_template() -> None:
    system, _ = build_messages('Format: {"triples": [["s", "r", "o"]]}\n{relations}', DOC)
    assert system.startswith('Format: {"triples": [["s", "r", "o"]]}\n')


def test_user_message_is_title_and_text() -> None:
    _, user = build_messages(TEMPLATE, DOC)
    assert user == f"Title: Escape from L.A.\nPassage: {TEXT}"


def test_prompt_file_has_one_relations_placeholder() -> None:
    template = (ROOT / "prompts" / "extract_triples.txt").read_text(encoding="utf-8")
    assert template.count("{relations}") == 1


# --------------------------------------------------------------------------- parse_triples


def test_parse_plain_list() -> None:
    assert parse_triples(GOOD) == [
        ["Escape from L.A.", "director", "John Carpenter"],
        ["Escape from L.A.", "publication date", "August 9, 1996"],
    ]


@pytest.mark.parametrize("raw", [None, "", "   ", BAD, '{"answer": "x"}'])
def test_parse_returns_none_without_a_list(raw: str | None) -> None:
    assert parse_triples(raw) is None


def test_parse_empty_list_is_valid() -> None:
    assert parse_triples("[]") == []
    assert parse_triples("  [ ]  ") == []


def test_parse_strips_code_fences() -> None:
    assert parse_triples(f"```json\n{GOOD}\n```") == parse_triples(GOOD)


def test_parse_ignores_brackets_inside_think() -> None:
    raw = '<think>maybe [["A", "director", "B"]]</think>\n[]'
    assert parse_triples(raw) == []


def test_parse_unclosed_think_is_no_list() -> None:
    assert parse_triples('<think>first I list [["A", "director", "B"]] and then') is None


def test_parse_list_inside_prose() -> None:
    raw = f"Here are the triples:\n{GOOD}\nI hope this helps."
    assert parse_triples(raw) == parse_triples(GOOD)


def test_parse_triples_key() -> None:
    assert parse_triples(f'{{"triples": {GOOD}}}') == parse_triples(GOOD)


def test_parse_trailing_commas() -> None:
    assert parse_triples('[["A", "director", "B"],]') == [["A", "director", "B"]]


def test_parse_single_quotes() -> None:
    assert parse_triples("[['A', 'director', 'B']]") == [["A", "director", "B"]]


def test_parse_salvages_a_cut_off_reply() -> None:
    raw = '[["A", "director", "B"], ["A", "publication date", "19'
    assert parse_triples(raw) == [["A", "director", "B"]]


def test_parse_salvage_handles_escaped_quotes() -> None:
    raw = '[["The \\"Kid\\"", "director", "X"], ["Y", "dir'
    assert parse_triples(raw) == [['The "Kid"', "director", "X"]]


def test_parse_salvages_when_other_brackets_surround_the_list() -> None:
    raw = 'From [p01066]: [["A", "director", "B"]] (see [1])'
    assert parse_triples(raw) == [["A", "director", "B"]]


def test_parse_does_not_validate_items() -> None:
    raw = '[["A", "B"], 5, {"subject": "A", "relation": "director", "object": "B"}]'
    assert parse_triples(raw) == [
        ["A", "B"],
        5,
        {"subject": "A", "relation": "director", "object": "B"},
    ]


# --------------------------------------------------------------------------- validate


def test_validate_keeps_good_triples_in_order() -> None:
    kept, rejected = validate(parse_triples(GOOD), "p01066")
    assert kept == [
        triple("Escape from L.A.", "director", "John Carpenter"),
        triple("Escape from L.A.", "publication date", "August 9, 1996"),
    ]
    assert rejected == []


def test_validate_accepts_dicts() -> None:
    kept, _ = validate([{"subject": "A", "relation": "director", "object": "B"}], "p1")
    assert kept == [triple("A", "director", "B", "p1")]


def test_validate_cleans_whitespace() -> None:
    kept, _ = validate([["  Escape  from\nL.A. ", "director", "John\tCarpenter "]], "p1")
    assert kept == [triple("Escape from L.A.", "director", "John Carpenter", "p1")]


@pytest.mark.parametrize("relation", ["Director", " director ", "DIRECTOR"])
def test_validate_relation_case_and_spaces(relation: str) -> None:
    kept, _ = validate([["A", relation, "B"]], "p1")
    assert [t.relation for t in kept] == ["director"]


@pytest.mark.parametrize("relation", ["date_of_birth", "Date  of   Birth", "DATE_OF birth"])
def test_validate_relation_underscores(relation: str) -> None:
    kept, _ = validate([["A", relation, "1 May 1950"]], "p1")
    assert [t.relation for t in kept] == ["date of birth"]


@pytest.mark.parametrize(
    "item",
    [
        ["A", "director"],
        ["A", "director", "B", "C"],
        "A director B",
        5,
        None,
        ["A", "publication date", 1996],
        [["A"], "director", "B"],
        {"subject": "A", "relation": "director"},
        {"subject": "A", "relation": "director", "object": None},
    ],
)
def test_validate_rejects_bad_shapes(item: object) -> None:
    kept, rejected = validate([item], "p1")
    assert kept == []
    assert len(rejected) == 1
    assert rejected[0].reason == "shape"
    assert rejected[0].item == item
    assert rejected[0].source_doc_id == "p1"


@pytest.mark.parametrize(
    "item", [["", "director", "B"], ["A", "director", "   "], ["A", " \n", "B"]]
)
def test_validate_rejects_empty_fields(item: list[str]) -> None:
    kept, rejected = validate([item], "p1")
    assert kept == []
    assert [r.reason for r in rejected] == ["empty"]


def test_validate_rejects_relations_outside_the_schema() -> None:
    item = ["Escape from L.A.", "distributor", "Paramount Pictures"]
    kept, rejected = validate([item], "p1")
    assert kept == []
    assert [(r.reason, r.item) for r in rejected] == [("relation", item)]


def test_validate_checks_empty_before_relation() -> None:
    _, rejected = validate([["", "born in", "B"]], "p1")
    assert [r.reason for r in rejected] == ["empty"]


def test_validate_rejects_duplicates_after_cleaning() -> None:
    items = [["A", "director", "B"], ["A ", "Director", " B"], ["A", "director", "B"]]
    kept, rejected = validate(items, "p1")
    assert kept == [triple("A", "director", "B", "p1")]
    assert [r.reason for r in rejected] == ["duplicate", "duplicate"]
    assert rejected[0].item == ["A ", "Director", " B"]


def test_validate_empty_list() -> None:
    assert validate([], "p1") == ([], [])


# --------------------------------------------------------------------------- is_grounded


@pytest.mark.parametrize(
    "obj",
    [
        "John Carpenter",
        "john carpenter",
        "August 9, 1996",
        "Paramount Pictures.",
        "Escape From L.A.",
        "1996",
        "Paramount Pictures (company)",  # trailing parenthetical dropped by normalize_entity
    ],
)
def test_grounded(obj: str) -> None:
    assert is_grounded(triple("Escape from L.A.", "director", obj), TEXT)


@pytest.mark.parametrize(
    "obj",
    [
        "Kurt Russell",  # not in the passage
        "9 August 1996",  # same date, written differently
        "Carpenter John",  # tokens in another order
        "Carpent",  # part of a word
        "199",  # part of a number
        "!!!",  # normalizes to nothing
        "",
    ],
)
def test_not_grounded(obj: str) -> None:
    assert not is_grounded(triple("Escape from L.A.", "director", obj), TEXT)


def test_grounded_ignores_accents() -> None:
    text = "La Haine is a 1995 film directed by Mathieu Kassovitz, born in Paris, Île-de-France."
    assert is_grounded(triple("Mathieu Kassovitz", "place of birth", "Ile-de-France"), text)


def test_grounded_checks_only_the_object() -> None:
    assert is_grounded(triple("Some Other Film", "director", "John Carpenter"), TEXT)


# --------------------------------------------------------------------------- extract_passage


def test_extract_one_call_when_the_reply_parses() -> None:
    client = FakeClient([GOOD])
    record = extract_passage(client, TEMPLATE, DOC)
    assert record == RawRecord(doc_id="p01066", outputs=[GOOD])
    assert client.calls == [build_messages(TEMPLATE, DOC)]


def test_extract_no_retry_for_an_empty_list() -> None:
    client = FakeClient(["[]"])
    assert extract_passage(client, TEMPLATE, DOC).outputs == ["[]"]
    assert len(client.calls) == 1


def test_extract_retries_once_with_a_changed_message() -> None:
    client = FakeClient([BAD, GOOD])
    record = extract_passage(client, TEMPLATE, DOC)
    assert record.outputs == [BAD, GOOD]
    system, user = build_messages(TEMPLATE, DOC)
    assert client.calls == [(system, user), (system, user + "\n\n" + RETRY_NOTE)]
    assert RETRY_NOTE.strip()


def test_extract_gives_up_after_one_retry() -> None:
    client = FakeClient([BAD, BAD, GOOD])
    assert extract_passage(client, TEMPLATE, DOC).outputs == [BAD, BAD]
    assert len(client.calls) == 2


# --------------------------------------------------------------------------- process_record


def test_process_keeps_valid_grounded_triples() -> None:
    result = process_record(RawRecord(doc_id="p01066", outputs=[MIXED]), DOC)
    assert result.doc_id == "p01066"
    assert result.parsed
    assert not result.retried
    assert result.kept == [triple("Escape from L.A.", "director", "John Carpenter")]
    assert sorted(r.reason for r in result.rejected) == ["duplicate", "relation", "ungrounded"]
    ungrounded = next(r for r in result.rejected if r.reason == "ungrounded")
    assert ungrounded.source_doc_id == "p01066"
    assert "9 August 1996" in str(ungrounded.item)


def test_process_uses_the_retry_when_the_first_reply_failed() -> None:
    result = process_record(RawRecord(doc_id="p01066", outputs=[BAD, GOOD]), DOC)
    assert result.parsed
    assert result.retried
    assert len(result.kept) == 2


def test_process_nothing_parsed() -> None:
    result = process_record(RawRecord(doc_id="p01066", outputs=[BAD, BAD]), DOC)
    assert not result.parsed
    assert result.retried
    assert result.kept == []
    assert result.rejected == []


def test_process_checks_groundedness_against_its_own_passage() -> None:
    raw = '[["John Carpenter", "date of birth", "January 16, 1948"]]'
    assert process_record(RawRecord(doc_id="p01750", outputs=[raw]), OTHER).kept
    with pytest.raises(ValueError):
        process_record(RawRecord(doc_id="p01750", outputs=[raw]), DOC)


# --------------------------------------------------------------------------- summarize


def results_for_stats() -> list:
    return [
        process_record(RawRecord(doc_id="p01066", outputs=[MIXED]), DOC),  # 4 items, kept 1
        process_record(RawRecord(doc_id="p01066", outputs=[BAD, GOOD]), DOC),  # retried, kept 2
        process_record(RawRecord(doc_id="p01750", outputs=[BAD, BAD]), OTHER),  # failed
        process_record(RawRecord(doc_id="p01750", outputs=['[["x"]]']), OTHER),  # 1 shape
    ]


def test_summarize_counts() -> None:
    assert summarize(results_for_stats()) == {
        "passages": 4,
        "invalid_first_try": 2,
        "invalid_after_retry": 1,
        "parsed_items": 7,
        "rejected": {"shape": 1, "empty": 0, "relation": 1, "duplicate": 1, "ungrounded": 1},
        "valid_before_filter": 4,
        "kept_after_filter": 3,
    }


def test_summarize_counts_add_up() -> None:
    stats = summarize(results_for_stats())
    rejected = stats["rejected"]
    checks = sum(rejected[r] for r in ("shape", "empty", "relation", "duplicate"))
    assert stats["parsed_items"] == stats["valid_before_filter"] + checks
    assert stats["valid_before_filter"] == stats["kept_after_filter"] + rejected["ungrounded"]


def test_summarize_nothing() -> None:
    stats = summarize([])
    assert stats["passages"] == 0
    assert stats["rejected"] == dict.fromkeys(REASONS, 0)


# --------------------------------------------------------------------------- run_extraction


def read_raw(path: Path) -> list[RawRecord]:
    return load_jsonl(str(path), RawRecord)


def test_run_saves_one_line_per_passage(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.jsonl"
    records = run_extraction(FakeClient([GOOD, "[]"]), TEMPLATE, [DOC, OTHER], raw_path)
    assert [r.doc_id for r in records] == ["p01066", "p01750"]
    assert read_raw(raw_path) == records


def test_run_resumes_from_the_saved_file(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.jsonl"
    done = RawRecord(doc_id="p01066", outputs=[GOOD])
    raw_path.write_text(done.model_dump_json() + "\n", encoding="utf-8")

    client = FakeClient(["[]"])
    records = run_extraction(client, TEMPLATE, [DOC, OTHER], raw_path)

    assert len(client.calls) == 1
    assert client.calls[0] == build_messages(TEMPLATE, OTHER)
    assert records == [done, RawRecord(doc_id="p01750", outputs=["[]"])]
    assert read_raw(raw_path) == records


def test_run_keeps_finished_passages_when_it_crashes(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.jsonl"
    client = FakeClient([GOOD, RuntimeError("CUDA out of memory")])
    with pytest.raises(RuntimeError):
        run_extraction(client, TEMPLATE, [DOC, OTHER], raw_path)
    assert read_raw(raw_path) == [RawRecord(doc_id="p01066", outputs=[GOOD])]


# --------------------------------------------------------------------------- write_outputs


def test_write_outputs(tmp_path: Path) -> None:
    results = results_for_stats()
    stats = write_outputs(results, tmp_path)

    assert stats == summarize(results)
    assert json.loads((tmp_path / "stats.json").read_text(encoding="utf-8")) == stats

    triples = load_jsonl(str(tmp_path / "triples.jsonl"), Triple)
    assert triples == [t for r in results for t in r.kept]

    lines = (tmp_path / "rejected.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == sum(len(r.rejected) for r in results)
    assert {"source_doc_id": "p01750", "reason": "shape", "item": ["x"]} in rows
