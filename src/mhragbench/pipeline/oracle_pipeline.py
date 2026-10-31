from pathlib import Path

from mhragbench.data.base import Answer, Label, Question
from mhragbench.data.loader import BaseIndex, load_jsonl
from mhragbench.pipeline.base import DEFAULT_DATA_DIR, Pipeline
from mhragbench.utils.config import LLMConfig


class OraclePipeline(Pipeline):
    def __init__(self, config: LLMConfig, data_dir: str = DEFAULT_DATA_DIR) -> None:
        super().__init__(config, data_dir)
        labels_path = Path(data_dir) / f"labels_{config.split}.jsonl"
        if not labels_path.exists():
            raise ValueError(
                f"oracle retrieval needs gold labels, but {labels_path} does not exist "
                "(only the dev split has labels)"
            )
        self.labels_index = BaseIndex(load_jsonl(str(labels_path), Label))

    def answer(self, question: Question) -> Answer:
        gold_ids = self.labels_index[question.qid].gold_doc_ids
        context = [self.documents_index[doc_id] for doc_id in gold_ids]
        return self.generator.generate(question, context)
