"""Tests for the data layer: schemas, JSONL I/O and BaseIndex.

Everything here runs on tiny in-memory fixtures. The tests marked `slow` read the
real course pack and are skipped by default (run them with `pytest -m slow`).
"""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from mhragbench.data.loader import BaseIndex, load_jsonl, write_jsonl
from mhragbench.data.schema import Answer, Document, Label, Question

REPO_ROOT = Path(__file__).resolve().parents[1]
PACK = REPO_ROOT / "data" / "course_pack_v1"
STARTER = REPO_ROOT / "starter" / "starter"

DOC_ROWS = [
    {
        "doc_id": "doc_1",
        "title": "Sina",
        "text": "sina is a good boy",
        "sentences": ["sina is a good boy"],
    },
    {
        "doc_id": "doc_2",
        "title": "Boat",
        "text": "sina is a bad boy",
        "sentences": ["sina is a bad boy"],
    },
    {
        "doc_id": "doc_3",
        "title": "Café",
        "text": "well how should I know",
        "sentences": ["well", "how should I know"],
    },
]


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def documents() -> list[Document]:
    return [Document(**row) for row in DOC_ROWS]


@pytest.fixture
def corpus_file(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in DOC_ROWS), encoding="utf-8")
    return path


@pytest.fixture
def answers() -> list[Answer]:
    return [
        Answer(
            qid="q1", answer="a1", retrieved=["doc_1", "doc_2"], cited=["doc_1"], abstained=False
        ),
        Answer(
            qid="q2", answer="a2", retrieved=["doc_2", "doc_3"], cited=["doc_2"], abstained=False
        ),
        Answer(qid="q3", answer="", retrieved=["doc_1", "doc_3"], cited=[], abstained=True),
    ]


# --------------------------------------------------------------------------- schemas


@pytest.mark.parametrize(
    ("record", "expected_key"),
    [
        (Document(**DOC_ROWS[0]), "doc_1"),
        (Question(qid="q1", question="who?", type="comparison"), "q1"),
        (Label(qid="q2", answer="yes", gold_doc_ids=["doc_1"], type="comparison"), "q2"),
        (Answer(qid="q3", answer="no", retrieved=[]), "q3"),
    ],
)
def test_key_returns_primary_key(record, expected_key):
    assert record.key == expected_key


def test_key_field_is_not_serialised():
    assert "key_field" not in Document(**DOC_ROWS[0]).model_dump()


def test_records_are_frozen():
    doc = Document(**DOC_ROWS[0])
    with pytest.raises(ValidationError):
        doc.title = "changed"


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        Document(**DOC_ROWS[0], extra_field=1)


def test_missing_required_field_is_rejected():
    row = {k: v for k, v in DOC_ROWS[0].items() if k != "title"}
    with pytest.raises(ValidationError):
        Document(**row)


def test_label_parses_course_pack_shape():
    raw = {
        "aliases": [],
        "answer": "no",
        "evidence_triples": [["A", "country of origin", "American"]],
        "gold_doc_ids": ["p02917", "p03365"],
        "gold_sentences": [["p02917", 0], ["p03365", 0]],
        "qid": "q0001",
        "type": "comparison",
    }
    label = Label(**raw)
    assert label.gold_sentences == [("p02917", 0), ("p03365", 0)]
    assert label.evidence_triples == [("A", "country of origin", "American")]


def test_label_optional_fields_default_to_empty():
    label = Label(qid="q1", answer="yes", gold_doc_ids=["doc_1"], type="comparison")
    assert label.aliases == []
    assert label.gold_sentences == []
    assert label.evidence_triples == []


def test_label_rejects_malformed_triple():
    with pytest.raises(ValidationError):
        Label(
            qid="q1",
            answer="yes",
            gold_doc_ids=["doc_1"],
            type="comparison",
            evidence_triples=[["subject", "relation"]],
        )


def test_answer_rejects_duplicate_retrieved():
    with pytest.raises(ValidationError, match="duplicate"):
        Answer(qid="q1", answer="a", retrieved=["doc_1", "doc_2", "doc_1"])


def test_answer_allows_empty_retrieved_for_closed_book():
    answer = Answer(qid="q1", answer="a", retrieved=[])
    assert answer.retrieved == []
    assert answer.cited is None
    assert answer.abstained is None


def test_answer_keeps_retrieved_order():
    ranked = ["doc_3", "doc_1", "doc_2"]
    assert Answer(qid="q1", answer="a", retrieved=ranked).retrieved == ranked


# --------------------------------------------------------------------------- load_jsonl


def test_load_jsonl(corpus_file, documents):
    loaded = load_jsonl(corpus_file, Document)
    assert len(loaded) == 3
    assert all(isinstance(doc, Document) for doc in loaded)
    assert loaded == documents


def test_load_jsonl_preserves_file_order(corpus_file):
    assert [doc.doc_id for doc in load_jsonl(corpus_file, Document)] == ["doc_1", "doc_2", "doc_3"]


def test_load_jsonl_accepts_str_path(corpus_file):
    assert len(load_jsonl(str(corpus_file), Document)) == 3


def test_load_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps(DOC_ROWS[0]) + "\n\n" + json.dumps(DOC_ROWS[1]) + "\n   \n", encoding="utf-8"
    )
    assert len(load_jsonl(path, Document)) == 2


def test_load_jsonl_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    assert load_jsonl(path, Document) == []


def test_load_jsonl_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_jsonl(tmp_path / "nope.jsonl", Document)


def test_load_jsonl_rejects_invalid_json(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"doc_id": "doc_1", text: "unquoted key"}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_jsonl(path, Document)


def test_load_jsonl_rejects_wrong_schema(corpus_file):
    with pytest.raises(ValidationError):
        load_jsonl(corpus_file, Question)


# --------------------------------------------------------------------------- write_jsonl


def test_write_jsonl(tmp_path, answers):
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, answers)
    assert path.exists()
    assert path.read_text(encoding="utf-8").count("\n") == len(answers)


def test_write_jsonl_each_line_is_one_json_object(tmp_path, answers):
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, answers)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["qid"] for line in lines] == ["q1", "q2", "q3"]


def test_write_then_load_round_trip(tmp_path, answers):
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, answers)
    assert load_jsonl(path, Answer) == answers


def test_write_jsonl_omits_unset_optional_fields(tmp_path):
    """score.py rejects `"cited": null`, so None fields must not be written at all."""
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [Answer(qid="q1", answer="a", retrieved=[])])
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row == {"qid": "q1", "answer": "a", "retrieved": []}


def test_write_jsonl_keeps_false_and_empty_values(tmp_path):
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [Answer(qid="q1", answer="", retrieved=[], cited=[], abstained=False)])
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["cited"] == []
    assert row["abstained"] is False
    assert row["answer"] == ""


def test_write_jsonl_only_writes_fields_the_scorer_allows(tmp_path, answers):
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, answers)
    allowed = {"qid", "answer", "retrieved", "cited", "abstained"}
    for line in path.read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) <= allowed


def test_write_jsonl_keeps_unicode_readable(tmp_path, documents):
    path = tmp_path / "corpus.jsonl"
    write_jsonl(path, documents)
    text = path.read_text(encoding="utf-8")
    assert "Café" in text
    assert load_jsonl(path, Document) == documents


def test_write_jsonl_empty_list(tmp_path):
    path = tmp_path / "empty.jsonl"
    write_jsonl(path, [])
    assert path.read_text(encoding="utf-8") == ""


def test_write_jsonl_overwrites_existing_file(tmp_path, answers):
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, answers)
    write_jsonl(path, answers[:1])
    assert len(load_jsonl(path, Answer)) == 1


# --------------------------------------------------------------------------- BaseIndex


def test_index_len_and_ids(documents):
    index = BaseIndex(documents)
    assert len(index) == 3
    assert index.item_ids == ["doc_1", "doc_2", "doc_3"]


def test_index_getitem_returns_record(documents):
    index = BaseIndex(documents)
    assert index["doc_2"] is documents[1]


def test_index_row_matches_load_order(documents):
    """Row i must be the i-th record: the embedding matrix relies on this alignment."""
    index = BaseIndex(documents)
    for i, doc in enumerate(documents):
        assert index.row(doc.doc_id) == i
        assert index.items[index.row(doc.doc_id)] is doc


def test_index_iterates_in_order(documents):
    assert list(BaseIndex(documents)) == documents


def test_index_contains(documents):
    index = BaseIndex(documents)
    assert "doc_1" in index
    assert "doc_99" not in index


def test_index_unknown_id_raises_key_error(documents):
    index = BaseIndex(documents)
    with pytest.raises(KeyError):
        index["doc_99"]
    with pytest.raises(KeyError):
        index.row("doc_99")


def test_index_rejects_duplicate_keys(documents):
    with pytest.raises(ValueError, match="duplicate"):
        BaseIndex([*documents, documents[0]])


def test_index_empty():
    index: BaseIndex[Document] = BaseIndex([])
    assert len(index) == 0
    assert index.item_ids == []


def test_index_works_for_questions_and_labels():
    questions = BaseIndex([Question(qid="q1", question="who?", type="comparison")])
    labels = BaseIndex([Label(qid="q1", answer="yes", gold_doc_ids=["doc_1"], type="comparison")])
    assert questions["q1"].question == "who?"
    assert labels["q1"].answer == "yes"


def test_index_from_file(corpus_file):
    index = BaseIndex(load_jsonl(corpus_file, Document))
    assert index["doc_3"].sentences == ["well", "how should I know"]


# --------------------------------------------------------------------------- real course pack

needs_pack = pytest.mark.skipif(not PACK.exists(), reason="course pack not downloaded")


@pytest.mark.slow
@needs_pack
def test_course_pack_loads_with_expected_sizes():
    assert len(BaseIndex(load_jsonl(PACK / "corpus.jsonl", Document))) == 3882
    assert len(BaseIndex(load_jsonl(PACK / "questions_dev.jsonl", Question))) == 300
    assert len(BaseIndex(load_jsonl(PACK / "questions_hidden.jsonl", Question))) == 300
    assert len(BaseIndex(load_jsonl(PACK / "labels_dev.jsonl", Label))) == 300


@pytest.mark.slow
@needs_pack
def test_course_pack_is_internally_consistent():
    corpus = BaseIndex(load_jsonl(PACK / "corpus.jsonl", Document))
    questions = BaseIndex(load_jsonl(PACK / "questions_dev.jsonl", Question))
    labels = BaseIndex(load_jsonl(PACK / "labels_dev.jsonl", Label))

    assert set(questions.item_ids) == set(labels.item_ids)
    for label in labels:
        assert label.type == questions[label.qid].type
        assert label.gold_doc_ids, f"{label.qid} has no gold passages"
        for doc_id in label.gold_doc_ids:
            assert doc_id in corpus
        for doc_id, sentence_index in label.gold_sentences:
            assert 0 <= sentence_index < len(corpus[doc_id].sentences)


@pytest.mark.slow
@needs_pack
def test_dev_and_hidden_questions_do_not_overlap():
    dev = load_jsonl(PACK / "questions_dev.jsonl", Question)
    hidden = load_jsonl(PACK / "questions_hidden.jsonl", Question)
    assert not {q.qid for q in dev} & {q.qid for q in hidden}


@pytest.mark.slow
@needs_pack
@pytest.mark.skipif(not (STARTER / "score.py").exists(), reason="starter scorer not present")
def test_written_predictions_pass_the_official_validator(tmp_path):
    """End to end: a file produced by write_jsonl is accepted by score.py --validate-only."""
    import subprocess

    questions = load_jsonl(PACK / "questions_dev.jsonl", Question)
    corpus = load_jsonl(PACK / "corpus.jsonl", Document)
    retrieved = [doc.doc_id for doc in corpus[:10]]
    predictions = [Answer(qid=q.qid, answer="yes", retrieved=retrieved) for q in questions]
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, predictions)

    result = subprocess.run(
        [
            sys.executable,
            str(STARTER / "score.py"),
            str(path),
            "--pack",
            str(PACK),
            "--split",
            "dev",
            "--validate-only",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr