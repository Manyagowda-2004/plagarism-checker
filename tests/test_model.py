"""Tests with the REAL model. Skipped if sentence-transformers is not installed."""
import pytest

pytest.importorskip("sentence_transformers")

from checker.comparison import cosine_matrix  # noqa: E402
from checker.embeddings import SentenceBertEncoder  # noqa: E402


def test_paraphrase_scores_above_unrelated():
    vectors = SentenceBertEncoder().encode([
        "Storage tanks must be covered to stop mosquitoes breeding.",
        "Keep a lid on the water container so mosquitoes cannot lay eggs.",
        "The football team won its final match on Saturday.",
    ])
    assert vectors.shape == (3, 384)
    scores = cosine_matrix(vectors[:1], vectors[1:])[0]
    assert scores[0] > scores[1]
