"""Tests for the citation/abstention parser."""

import pytest

from mhragbench.generator.parsing import ParsedResponse, parse_cited_response

ALLOWED = {"p00001", "p00002", "p00003"}
GOOD = '{"answer": "Paris", "cited": ["p00001", "p00002"], "abstained": false}'
PARIS = ParsedResponse("Paris", ["p00001", "p00002"], False, True)
ABSTAIN = ParsedResponse("", [], True, True)


def parse(raw: str | None) -> ParsedResponse:
    return parse_cited_response(raw, ALLOWED)


@pytest.mark.parametrize(
    "raw",
    [
        GOOD,
        f"<think>\nPassage p00001 mentions {{Paris}}.\n</think>\n{GOOD}",
        f"The passages mention Paris.\n</think>\n{GOOD}",  # opening tag was in the prompt
        f"```json\n{GOOD}\n```",
        f"Sure! Here is the answer:\n{GOOD}\nHope this helps.",
        f'{{"answer": "London", "cited": ["p00003"]}}\nCorrection: {GOOD}',  # last one wins
        "{'answer': 'Paris', 'cited': ['p00001', 'p00002'], 'abstained': False}",
        '{"answer": "Paris", "cited": ["p00001", "p00002",], "abstained": false,}',
        '{"answer": "Paris", "cited": "p00001, p00002", "abstained": false}',
        '{"answer": "Paris", "cited": ["[p00001]", "p00002", "p00001"], "abstained": false}',
    ],
    ids=[
        "clean",
        "think-block",
        "stray-close-think",
        "code-fence",
        "text-around",
        "last-reply-wins",
        "python-dict",
        "trailing-commas",
        "cited-as-string",
        "cited-brackets-and-duplicates",
    ],
)
def test_reads_the_reply(raw):
    assert parse(raw) == PARIS


@pytest.mark.parametrize(
    "raw",
    [
        '{"answer": "", "cited": [], "abstained": true}',
        '{"answer": "Paris", "cited": ["p00001"], "abstained": true}',  # answer is cleared
        '{"answer": "", "cited": ["p00001"], "abstained": false}',  # empty answer abstains
        '{"answer": "Unknown.", "cited": ["p00001"], "abstained": false}',  # refusal phrase
        '{"answer": "Paris", "abstained": "yes"}',
    ],
)
def test_abstentions(raw):
    assert parse(raw) == ABSTAIN


def test_ids_not_in_context_are_dropped_and_reported():
    result = parse('{"answer": "Paris", "cited": ["p00001", "p09999"], "abstained": false}')
    assert result.cited == ["p00001"]
    assert result.invalid_cited == ["p09999"]


def test_apostrophe_in_answer():
    result = parse('{"answer": "Conan O\'Brien", "cited": ["p00001"], "abstained": false}')
    assert result.answer == "Conan O'Brien"


@pytest.mark.parametrize(
    ("raw", "answer"),
    [
        ("Paris\nbecause passage p00001 says so", "Paris"),
        ("Answer: Paris", "Paris"),
    ],
)
def test_plain_text_falls_back_to_first_line(raw, answer):
    assert parse(raw) == ParsedResponse(answer, [], False, False)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        None,
        "   \n ",
        "<think>only thinking, cut off by the token limit",
        '{"answer": "Paris", "cited": ["p0',  # truncated object
        "{{{",
    ],
)
def test_nothing_usable_abstains(raw):
    assert parse(raw) == ParsedResponse("", [], True, False)


@pytest.mark.parametrize(
    "raw",
    ['{"answer": "Paris", "cited": 7}', '{"answer": ["a", "b"], "abstained": null}'],
)
def test_odd_field_types_do_not_raise(raw):
    assert isinstance(parse(raw), ParsedResponse)
