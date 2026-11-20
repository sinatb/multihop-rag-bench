# multihop-rag-bench
Benchmark for different methods on multi hop question answering task.

## Setup
Dependencies live in `pyproject.toml` and are locked in `uv.lock`.

```bash
uv sync                    # core + dev tools (enough for tests and score.py)
uv sync --extra models     # + torch (CPU build), transformers, sentence-transformers, faiss
uv sync --all-extras       # + mlflow
```

Run anything through `uv run`, e.g.

```bash
uv run pytest
uv run python starter/score.py runs/dev/dense/predictions.jsonl --pack data/course_pack_v1 --split dev
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

On Kaggle the notebook installs `pip install "<repo>[models]"`, which keeps Kaggle's CUDA torch.
