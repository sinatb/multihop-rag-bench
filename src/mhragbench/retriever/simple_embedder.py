import numpy as np

from mhragbench.utils.config import LLMConfig, parse_config


class SimpleEmbedder:
    """
    Wraps the sentence-transformers model named in the run config (models.embedder).
    Vectors are L2-normalised, so an inner-product FAISS index gives cosine similarity.
    """

    def __init__(self, path: str):
        self.config: LLMConfig = parse_config(path)
        if self.config.embedder_name is None:
            raise ValueError(f"{path} has no models.embedder set")
        # imported lazily so the package can be used without torch installed;
        # sentence-transformers picks the GPU on its own when one is available
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.config.embedder_name)

    def embed(self, text: str) -> np.ndarray:
        vector = self.model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vector, dtype=np.float32)
