"""Sentence-BERT embeddings."""
import json
import urllib.request

import numpy as np

from .config import MODEL_NAME


class SentenceBertEncoder:
    """all-MiniLM-L6-v2. Downloads the model on first use, then uses the cache.

    Documents are processed on this machine; their text is not sent anywhere.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # slow import

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=32, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

    def count_truncated(self, texts: list[str]) -> int:
        """How many texts exceed the model's input limit and get cut off."""
        limit = self.model.max_seq_length
        return sum(len(self.model.tokenizer(t)["input_ids"]) > limit for t in texts)


class CohereEncoder:
    """Hosted embeddings for small servers. All sentences ARE sent to Cohere."""

    MODEL = "embed-v4.0"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), 96):  # API limit per request
            body = {"model": self.MODEL, "input_type": "clustering",
                    "embedding_types": ["float"], "texts": texts[start:start + 96]}
            request = urllib.request.Request(
                "https://api.cohere.com/v2/embed", data=json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=60) as response:
                vectors += json.load(response)["embeddings"]["float"]
        return np.array(vectors, dtype=np.float32)
