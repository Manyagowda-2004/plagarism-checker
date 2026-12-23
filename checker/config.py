"""Settings and category names.

The thresholds are starting heuristics, NOT validated cut-offs. Calibrate them
on labelled examples from your own subject area before relying on them.
"""
from dataclasses import asdict, dataclass

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EXACT = "Exact match"
NEAR_VERBATIM = "Near-verbatim"
PARAPHRASE = "Possible paraphrase"
SEMANTIC = "Semantically similar"
NO_MATCH = "No match above threshold"

CATEGORIES = (EXACT, NEAR_VERBATIM, PARAPHRASE, SEMANTIC, NO_MATCH)
MATCHED = CATEGORIES[:-1]

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_SENTENCES = 5000

DISCLAIMER = (
    "Similarity is not proof of plagiarism. Quotations, citations, common phrases, "
    "shared sources and shared subject matter all raise similarity. A person must "
    "review each match in context."
)


@dataclass(frozen=True)
class Settings:
    semantic_threshold: float = 0.60    # minimum cosine to report a match
    paraphrase_threshold: float = 0.75  # cosine at or above: possible paraphrase
    near_verbatim_overlap: float = 0.80  # word-sequence similarity (0-1)
    passage_threshold: float = 0.70
    passage_size: int = 3               # sentences per passage window
    min_words: int = 4                  # shorter fragments are skipped

    def __post_init__(self):
        if not 0 <= self.semantic_threshold <= self.paraphrase_threshold <= 1:
            raise ValueError("Need 0 <= semantic threshold <= paraphrase threshold <= 1.")
        if self.passage_size < 2 or self.min_words < 1:
            raise ValueError("passage_size must be >= 2 and min_words >= 1.")

    def as_dict(self):
        return asdict(self)
