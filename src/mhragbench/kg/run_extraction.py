import argparse
import json
import shutil
import time
from pathlib import Path

from mhragbench.data.base import Document
from mhragbench.data.loader import load_jsonl
from mhragbench.kg.extraction import Client, process_record, run_extraction, write_outputs
from mhragbench.utils.config import ExtractionConfig, parse_extraction_config


class LazyClient:
    def __init__(self, model: str, max_tokens: int) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.calls = 0
        self._client = None

    def complete(self, system: str, user: str) -> str:
        if self._client is None:
            from mhragbench.generator.transformers_client import TransformersClient

            self._client = TransformersClient(self.model, max_tokens=self.max_tokens)
        self.calls += 1
        return self._client.complete(system, user)


def subset_documents(config: ExtractionConfig) -> list[Document]:
    ids = Path(config.subset_file).read_text(encoding="utf-8").split()
    corpus = {doc.doc_id: doc for doc in load_jsonl(config.corpus_file, Document)}
    missing = [doc_id for doc_id in ids if doc_id not in corpus]
    if missing:
        raise KeyError(f"subset ids not in the corpus: {missing[:5]}")
    return [corpus[doc_id] for doc_id in ids]


def main(
    config_path: str, out_dir: str, limit: int | None = None, client: Client | None = None
) -> dict:
    config = parse_extraction_config(config_path)
    docs = subset_documents(config)
    if limit:
        docs = docs[:limit]
    template = Path(config.prompt_file).read_text(encoding="utf-8")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, out / "run_config.yaml")
    if client is None:
        client = LazyClient(config.model_name, config.max_new_tokens)

    start = time.time()
    records = run_extraction(client, template, docs, out / "raw.jsonl")
    minutes = (time.time() - start) / 60

    results = [process_record(record, doc) for record, doc in zip(records, docs, strict=True)]
    stats = write_outputs(results, out)
    timing = {"minutes": round(minutes, 1), "llm_calls": getattr(client, "calls", None)}
    (out / "timing.json").write_text(json.dumps(timing) + "\n", encoding="utf-8")
    return stats


def cli() -> None:
    parser = argparse.ArgumentParser(description="Run triple extraction over the phase 3 subset.")
    parser.add_argument("--config", default="configs/kg_extraction.yml")
    parser.add_argument("--out", default="runs/kg_extraction")
    parser.add_argument("--limit", type=int, default=None, help="only the first N passages")
    args = parser.parse_args()
    print(json.dumps(main(args.config, args.out, args.limit), indent=2))


if __name__ == "__main__":
    cli()
