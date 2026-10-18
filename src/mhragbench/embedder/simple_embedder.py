import numpy as np

from mhragbench.utils.config import LLMConfig, parse_config


class SimpleEmbedder:
    def __init__(self, path: str):
        self.config: LLMConfig = parse_config(path)
        if self.config.embedder_name is None:
            raise ValueError(f"{path} has no models.embedder set")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.config.embedder_name)

    def embed(self, text: str) -> np.ndarray:
        vector = self.model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vector, dtype=np.float32)
