"""Tests for the generator layer: config parsing and BasicGenerator.

The LLM is replaced by a fake client, so nothing here needs torch or a model.
"""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from mhragbench.data.base import Answer, AnswerDebug, Document, Question
from mhragbench.data.loader import load_jsonl, write_jsonl
from mhragbench.generator.basic_generator import BasicGenerator
from mhragbench.utils.config import LLMConfig, RetrievalConfig, parse_config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO_ROOT / "starter" / "example_run_config.yaml"

MODEL_NAME = "Qwen/Qwen3-8B"
SYSTEM_PROMPT = "Answer with a short phrase only."
QUESTION = Question(qid="q1", question="Who is a good boy?", type="compositional")
CONTEXT = [
    Document(doc_id="doc_1", title="Sina", text="sina is a good boy", sentences=[]),
    Document(doc_id="doc_2", title="Boat", text="a boat is not a boy", sentences=[]),
]


def make_config(prompt_file: str) -> dict:
    return {
        "system_name": "closed_book",
        "split": "dev",
        "models": {
            "llm": {"name": "Qwen/Qwen3-8B", "temperature": 0},
            "embedder": None,
            "reranker": None,
        },
        "settings": {
            "retrieval": {"unit": "passage", "method": "dense", "k": 5},
            "max_context_tokens": 1800,
            "prompt_file": prompt_file,
        },
    }


def without_debug(answer: Answer) -> Answer:
    """Answer compares its debug info too, which a hand-built or loaded Answer lacks."""
    return answer.model_copy(update={"debug": None})


class FakeClient:
    def __init__(self, response: str = "sina") -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.response

    def count_tokens(self, text: str) -> int:
        # whitespace words stand in for the LLM tokenizer
        return len(text.split())


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def prompt_file(tmp_path: Path) -> Path:
    path = tmp_path / "strict.txt"
    path.write_text(SYSTEM_PROMPT + "\n", encoding="utf-8")
    return path


@pytest.fixture
def config_file(tmp_path: Path, prompt_file: Path) -> Path:
    path = tmp_path / "run_config.yaml"
    path.write_text(yaml.safe_dump(make_config(str(prompt_file))), encoding="utf-8")
    return path


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def generator(client: FakeClient) -> BasicGenerator:
    return BasicGenerator(MODEL_NAME, SYSTEM_PROMPT, client=client)


# --------------------------------------------------------------------------- parse_config


def test_parse_config_reads_all_fields(config_file, prompt_file):
    config = parse_config(str(config_file))
    assert config == LLMConfig(
        system_name="closed_book",
        model_name="Qwen/Qwen3-8B",
        split="dev",
        model_temp=0.0,
        embedder_name=None,
        reranker_name=None,
        retrieval_conf=RetrievalConfig(unit="passage", method="dense", k=5),
        max_context_tokens=1800,
        prompt_file=str(prompt_file),
    )


def test_parse_config_example_run_config(tmp_path):
    # The starter example predates settings.retrieval.method, so add it to a copy.
    data = yaml.safe_load(EXAMPLE_CONFIG.read_text(encoding="utf-8"))
    data["settings"]["retrieval"]["method"] = "dense"
    path = tmp_path / "example_run_config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    config = parse_config(str(path))
    assert config.model_name == "Qwen/Qwen3-8B"
    assert config.split == "hidden"
    assert config.embedder_name == "BAAI/bge-small-en-v1.5"
    assert config.reranker_name is None
    assert config.retrieval_conf == RetrievalConfig(unit="passage", method="dense", k=5)
    assert config.prompt_file == "prompts/strict.txt"


def test_parse_config_null_retrieval(tmp_path):
    data = make_config("prompt.txt")
    data["settings"]["retrieval"] = None
    path = tmp_path / "closed_book.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert parse_config(str(path)).retrieval_conf is None


def test_parse_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_config(str(tmp_path / "missing.yaml"))


@pytest.mark.parametrize(
    "drop",
    [
        ("split",),
        ("models", "llm"),
        ("settings", "max_context_tokens"),
        ("settings", "prompt_file"),
    ],
)
def test_parse_config_missing_key_raises(tmp_path, drop):
    data = make_config("prompt.txt")
    parent = data
    for key in drop[:-1]:
        parent = parent[key]
    del parent[drop[-1]]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(KeyError):
        parse_config(str(path))


def test_parse_config_rejects_wrong_type(tmp_path):
    data = make_config("prompt.txt")
    data["settings"]["retrieval"]["k"] = "many"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError):
        parse_config(str(path))


# --------------------------------------------------------------------------- BasicGenerator


def test_generator_keeps_system_prompt_and_client(generator, client):
    assert generator.system_prompt == SYSTEM_PROMPT
    assert generator.client is client


def test_generate_returns_answer(generator):
    assert without_debug(generator.generate(QUESTION)) == Answer(
        qid="q1", answer="sina", retrieved=[]
    )


def test_generate_calls_client_once_with_system_prompt(generator, client):
    generator.generate(QUESTION)
    assert client.calls == [(SYSTEM_PROMPT, f"Question: {QUESTION.question}\nAnswer:")]


def test_generate_without_context_is_closed_book(generator, client):
    assert generator.generate(QUESTION) == generator.generate(QUESTION, [])
    assert client.calls[0] == client.calls[1]
    assert "Context" not in client.calls[0][1]


def test_generate_retrieved_follows_context_order(generator):
    assert generator.generate(QUESTION, CONTEXT).retrieved == ["doc_1", "doc_2"]
    assert generator.generate(QUESTION, CONTEXT[::-1]).retrieved == ["doc_2", "doc_1"]


def test_generate_answer_round_trips_through_write_jsonl(generator, tmp_path):
    answer = generator.generate(QUESTION, CONTEXT)
    path = tmp_path / "predictions.jsonl"
    write_jsonl(str(path), [answer])
    assert load_jsonl(str(path), Answer) == [without_debug(answer)]


def test_generate_includes_context_in_order(generator, client):
    generator.generate(QUESTION, CONTEXT)
    prompt = client.calls[0][1]
    assert prompt.startswith("Context:")
    assert prompt.index("[doc_1] Sina") < prompt.index("[doc_2] Boat")
    assert "sina is a good boy" in prompt
    assert prompt.endswith(f"Question: {QUESTION.question}\nAnswer:")


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("sina", "sina"),
        ("  sina  ", "sina"),
        ("Answer: sina", "sina"),
        ("answer:sina", "sina"),
        ("\n\nsina\nbecause the text says so", "sina"),
        ("", ""),
        ("   \n  ", ""),
    ],
)
def test_parse_answer(response, expected):
    assert BasicGenerator.parse_answer(response) == expected


def test_generate_parses_raw_response():
    client = FakeClient("Answer: sina\nIt says so in doc_1.")
    result = BasicGenerator(MODEL_NAME, SYSTEM_PROMPT, client=client).generate(QUESTION)
    assert result.answer == "sina"


# --------------------------------------------------------------------------- context budget


def budget_generator(client: FakeClient, limit: int | None) -> BasicGenerator:
    return BasicGenerator(MODEL_NAME, SYSTEM_PROMPT, client=client, context_limit=limit)


def prompt_tokens(client: FakeClient, docs: list[Document]) -> int:
    """Tokens of the full prompt built from docs."""
    return client.count_tokens(BasicGenerator.build_prompt(QUESTION, docs))


def kept_ids(generator: BasicGenerator, context: list[Document]) -> list[str]:
    return [doc.doc_id for doc in generator.choose_docs(QUESTION, context).kept]


def test_no_limit_keeps_every_passage(client):
    packed = budget_generator(client, None).choose_docs(QUESTION, CONTEXT)
    assert packed.kept == CONTEXT
    assert packed.n_tokens == prompt_tokens(client, CONTEXT)


def test_budget_that_fits_everything_keeps_every_passage(client):
    limit = prompt_tokens(client, CONTEXT) + 100
    assert kept_ids(budget_generator(client, limit), CONTEXT) == ["doc_1", "doc_2"]


def test_budget_exactly_on_a_boundary_keeps_that_passage(client):
    limit = prompt_tokens(client, CONTEXT[:1])
    packed = budget_generator(client, limit).choose_docs(QUESTION, CONTEXT)
    assert packed.kept == CONTEXT[:1]
    assert packed.n_tokens == limit


def test_budget_one_below_a_boundary_drops_that_passage(client):
    limit = prompt_tokens(client, CONTEXT) - 1
    assert kept_ids(budget_generator(client, limit), CONTEXT) == ["doc_1"]


def test_budget_keeps_rank_order_and_hard_cuts(client):
    # The budget fits doc_1 + doc_2, but "big" sits between them. A hard cut stops at "big"
    # and never skips ahead to the lower-ranked doc_2.
    big = Document(doc_id="big", title="Big", text="word " * 50, sentences=[])
    limit = prompt_tokens(client, CONTEXT)
    assert kept_ids(budget_generator(client, limit), [CONTEXT[0], big, CONTEXT[1]]) == ["doc_1"]


def test_budget_smaller_than_first_passage_keeps_nothing(client):
    limit = prompt_tokens(client, CONTEXT[:1]) - 1
    packed = budget_generator(client, limit).choose_docs(QUESTION, CONTEXT)
    assert packed.kept == []
    assert packed.n_tokens == prompt_tokens(client, [])


def test_empty_context_keeps_nothing(client):
    assert budget_generator(client, 1000).choose_docs(QUESTION, []).kept == []


@pytest.mark.parametrize("limit", [5, 12, 15, 20, 25, 30, 1000])
def test_budget_is_never_exceeded_when_context_is_kept(client, limit):
    packed = budget_generator(client, limit).choose_docs(QUESTION, CONTEXT)
    assert packed.n_tokens == prompt_tokens(client, packed.kept)
    if packed.kept:
        assert packed.n_tokens <= limit


def test_budget_counts_the_full_prompt_not_passages_alone(client):
    # The passages alone fit, but not together with the header, separators and question.
    passages_only = sum(client.count_tokens(f"[{d.doc_id}] {d.title}\n{d.text}") for d in CONTEXT)
    assert len(budget_generator(client, passages_only).choose_docs(QUESTION, CONTEXT).kept) < 2


def test_generate_sends_only_kept_passages(client):
    limit = prompt_tokens(client, CONTEXT[:1])
    budget_generator(client, limit).generate(QUESTION, CONTEXT)
    assert client.calls[0][1] == BasicGenerator.build_prompt(QUESTION, CONTEXT[:1])


def test_generate_with_no_room_for_context_is_closed_book(client):
    limit = prompt_tokens(client, CONTEXT[:1]) - 1
    budget_generator(client, limit).generate(QUESTION, CONTEXT)
    assert client.calls[0][1] == f"Question: {QUESTION.question}\nAnswer:"


def test_generate_keeps_full_ranking_in_retrieved_when_context_is_cut(client):
    limit = prompt_tokens(client, CONTEXT[:1])
    answer = budget_generator(client, limit).generate(QUESTION, CONTEXT)
    assert answer.retrieved == ["doc_1", "doc_2"]
    assert "[doc_2]" not in client.calls[0][1]


# --------------------------------------------------------------------------- cited output


def cite_generator(reply: str, limit: int | None = None) -> tuple[BasicGenerator, FakeClient]:
    client = FakeClient(reply)
    return BasicGenerator(
        MODEL_NAME, SYSTEM_PROMPT, client=client, context_limit=limit, cite=True
    ), client


def test_cited_generate_fills_answer_cited_and_abstained():
    generator, _ = cite_generator('{"answer": "sina", "cited": ["doc_1"], "abstained": false}')
    assert without_debug(generator.generate(QUESTION, CONTEXT)) == Answer(
        qid="q1", answer="sina", retrieved=["doc_1", "doc_2"], cited=["doc_1"], abstained=False
    )


def test_cited_generate_abstention():
    generator, _ = cite_generator('{"answer": "", "cited": [], "abstained": true}')
    answer = generator.generate(QUESTION, CONTEXT)
    assert (answer.answer, answer.cited, answer.abstained) == ("", [], True)
    assert answer.retrieved == ["doc_1", "doc_2"]


def test_cited_ids_must_be_in_the_packed_context_not_just_retrieved():
    reply = '{"answer": "sina", "cited": ["doc_1", "doc_2"], "abstained": false}'
    client = FakeClient(reply)
    limit = prompt_tokens(client, CONTEXT[:1])  # only doc_1 fits
    generator = BasicGenerator(
        MODEL_NAME, SYSTEM_PROMPT, client=client, context_limit=limit, cite=True
    )
    answer = generator.generate(QUESTION, CONTEXT)
    assert answer.retrieved == ["doc_1", "doc_2"]
    assert answer.cited == ["doc_1"]


def test_cited_answer_round_trips_through_write_jsonl(tmp_path):
    generator, _ = cite_generator('{"answer": "sina", "cited": ["doc_1"], "abstained": false}')
    answer = generator.generate(QUESTION, CONTEXT)
    path = tmp_path / "predictions.jsonl"
    write_jsonl(str(path), [answer])
    assert load_jsonl(str(path), Answer) == [without_debug(answer)]
    assert "debug" not in path.read_text(encoding="utf-8")


def test_parse_config_reads_output_settings(tmp_path, prompt_file):
    data = make_config(str(prompt_file))
    data["settings"]["output_format"] = "cited"
    data["settings"]["max_new_tokens"] = 128
    path = tmp_path / "cited.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    config = parse_config(str(path))
    assert (config.output_format, config.max_new_tokens) == ("cited", 128)


def test_parse_config_output_settings_default_to_phase_1(config_file):
    config = parse_config(str(config_file))
    assert (config.output_format, config.max_new_tokens) == ("plain", 32)


def test_parse_config_rejects_unknown_output_format(tmp_path, prompt_file):
    data = make_config(str(prompt_file))
    data["settings"]["output_format"] = "xml"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError):
        parse_config(str(path))


# --------------------------------------------------------------------------- debug info


def test_plain_debug_records_packing_and_raw_reply(client):
    limit = prompt_tokens(client, CONTEXT[:1])
    answer = budget_generator(client, limit).generate(QUESTION, CONTEXT)
    assert answer.debug == AnswerDebug(
        kept=["doc_1"], n_tokens=limit, raw_response="sina", parse_ok=None
    )


def test_cited_debug_records_parse_result():
    reply = '<think>x</think>{"answer": "sina", "cited": ["doc_1", "p09999"], "abstained": false}'
    generator, _ = cite_generator(reply)
    debug = generator.generate(QUESTION, CONTEXT).debug
    assert debug.kept == ["doc_1", "doc_2"]
    assert debug.raw_response == reply
    assert debug.parse_ok is True
    assert debug.invalid_cited == ["p09999"]


def test_cited_debug_flags_unparseable_reply():
    generator, _ = cite_generator('{"answer": "sina", "cited": ["doc')
    answer = generator.generate(QUESTION, CONTEXT)
    assert answer.abstained is True
    assert answer.debug.parse_ok is False
