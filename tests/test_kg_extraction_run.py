"""Tests for the extraction runner (mhragbench/kg/run_extraction.py) and its config.

The runner is checked end to end on a two-passage corpus with a scripted client; the real
config is checked against the files it points to.
"""

import json
from pathlib import Path

import pytest
import yaml

from mhragbench.data.base import Document
from mhragbench.data.loader import load_jsonl
from mhragbench.kg.base import Triple
from mhragbench.kg.extraction import RawRecord
from mhragbench.kg.run_extraction import LazyClient, main, subset_documents
from mhragbench.utils.config import parse_extraction_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "kg_extraction.yml"

DOCS = [
    Document(
        doc_id="p1",
        title="Escape from L.A.",
        text="Escape from L.A. is a 1996 film directed by John Carpenter.",
        sentences=["Escape from L.A. is a 1996 film directed by John Carpenter."],
    ),
    Document(
        doc_id="p2",
        title="John Carpenter",
        text="John Carpenter (born January 16, 1948) is an American filmmaker.",
        sentences=["John Carpenter (born January 16, 1948) is an American filmmaker."],
    ),
    Document(doc_id="p3", title="Not in the subset", text="Unused.", sentences=["Unused."]),
]
REPLIES = {
    "p1": '[["Escape from L.A.", "director", "John Carpenter"]]',
    "p2": '[["John Carpenter", "date of birth", "16 January 1948"]]',  # ungrounded
}


class ScriptedClient:
    """Replies by passage title; fails the test if called when it should not be."""

    def __init__(self, allowed: bool = True) -> None:
        self.allowed = allowed
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        assert self.allowed, "the model was called although raw.jsonl was complete"
        self.calls += 1
        doc = next(d for d in DOCS if user.startswith(f"Title: {d.title}\n"))
        return REPLIES[doc.doc_id]


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(d.model_dump_json() + "\n" for d in DOCS), encoding="utf-8")
    subset = tmp_path / "subset.txt"
    subset.write_text("p2\np1\n", encoding="utf-8")  # file order, not corpus order
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Extract.\n{relations}\n", encoding="utf-8")
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data["settings"] |= {
        "subset_file": str(subset),
        "corpus_file": str(corpus),
        "prompt_file": str(prompt),
    }
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- config


def test_real_config_parses_and_points_to_real_files() -> None:
    config = parse_extraction_config(str(CONFIG))
    assert config.model_name == "Qwen/Qwen3-8B"
    assert config.max_new_tokens == 512
    for path in (config.subset_file, config.corpus_file, config.prompt_file):
        assert (ROOT / path).exists(), path


@pytest.mark.skipif(
    not (ROOT / "data" / "course_pack_v1" / "corpus.jsonl").exists(), reason="pack missing"
)
def test_real_subset_is_200_corpus_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    docs = subset_documents(parse_extraction_config(str(CONFIG)))
    assert len(docs) == 200
    assert len({d.doc_id for d in docs}) == 200


def test_subset_keeps_file_order_and_rejects_unknown_ids(config_path: Path) -> None:
    config = parse_extraction_config(str(config_path))
    assert [d.doc_id for d in subset_documents(config)] == ["p2", "p1"]

    Path(config.subset_file).write_text("p1\np999\n", encoding="utf-8")
    with pytest.raises(KeyError):
        subset_documents(config)


# --------------------------------------------------------------------------- main


def test_main_writes_every_output(config_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    client = ScriptedClient()
    stats = main(str(config_path), str(out), client=client)

    assert client.calls == 2
    assert stats["passages"] == 2
    assert stats["kept_after_filter"] == 1
    assert stats["rejected"]["ungrounded"] == 1
    assert json.loads((out / "stats.json").read_text(encoding="utf-8")) == stats

    assert [r.doc_id for r in load_jsonl(str(out / "raw.jsonl"), RawRecord)] == ["p2", "p1"]
    assert load_jsonl(str(out / "triples.jsonl"), Triple) == [
        Triple(
            subject="Escape from L.A.",
            relation="director",
            object="John Carpenter",
            source_doc_id="p1",
        )
    ]
    assert (out / "rejected.jsonl").exists()
    assert (out / "run_config.yaml").read_text() == config_path.read_text()
    assert json.loads((out / "timing.json").read_text())["llm_calls"] == 2


def test_main_rerun_does_not_call_the_model(config_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    first = main(str(config_path), str(out), client=ScriptedClient())
    again = main(str(config_path), str(out), client=ScriptedClient(allowed=False))
    assert again == first


def test_main_limit(config_path: Path, tmp_path: Path) -> None:
    stats = main(str(config_path), str(tmp_path / "out"), limit=1, client=ScriptedClient())
    assert stats["passages"] == 1


def test_lazy_client_loads_nothing_until_called() -> None:
    client = LazyClient("Qwen/Qwen3-8B", max_tokens=512)
    assert client._client is None
    assert client.calls == 0
