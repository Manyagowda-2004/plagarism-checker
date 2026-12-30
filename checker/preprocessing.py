"""Text cleaning and sentence splitting (rule based, no downloads needed)."""
import re
import unicodedata
from dataclasses import dataclass

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g",
    "i.e", "fig", "figs", "eq", "no", "vol", "pp", "al", "approx", "dept",
    "inc", "ltd", "co", "cf",
}
# Sentence end: . ! ? or the Devanagari danda, optional closing quote, then space.
_BOUNDARY = re.compile(r"""(?:[.!?]+|।)["')\]]*\s+""")


@dataclass(frozen=True)
class Sentence:
    index: int      # 1-based position among kept sentences
    paragraph: int  # 1-based paragraph number
    text: str       # cleaned text; case and punctuation kept for the model

    @property
    def key(self) -> str:
        return normalize_for_match(self.text)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"‘": "'", "’": "'",
                                         "“": '"', "”": '"'}))
    text = re.sub(r"[­​﻿]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Lower-cased words. Keeps combining marks (needed for Indic scripts),
    decimals, and signs such as % + - that change meaning."""
    text = clean_text(text).casefold()
    text = "".join(
        c if unicodedata.category(c)[0] in "LMNS" or c in "'.,%-" else " "
        for c in text
    )
    words = (w.strip("'.,") for w in text.split())
    return [w for w in words if w.strip("-")]


def normalize_for_match(text: str) -> str:
    return " ".join(tokenize(text))


def split_sentences(paragraph: str) -> list[str]:
    text = clean_text(paragraph)
    sentences, start = [], 0
    for match in _BOUNDARY.finditer(text):
        before = text[start:match.start()]
        last = before.split()[-1].lstrip("(\"'").casefold() if before.split() else ""
        following = text[match.end():match.end() + 1]
        if match.group().startswith(".") and (
            last in _ABBREVIATIONS
            or (len(last) == 1 and last.isalpha() and last != "i")  # initials
        ):
            continue
        if following.islower():
            continue
        sentences.append(text[start:match.end()].strip())
        start = match.end()
    if text[start:].strip():
        sentences.append(text[start:].strip())
    return sentences


def prepare(paragraphs: list[str], min_words: int) -> tuple[list[Sentence], int]:
    """Return (kept sentences, number of short fragments skipped)."""
    kept, skipped = [], 0
    for p_number, paragraph in enumerate(paragraphs, start=1):
        for text in split_sentences(paragraph):
            if len(tokenize(text)) < min_words:
                skipped += 1
                continue
            kept.append(Sentence(len(kept) + 1, p_number, text))
    return kept, skipped
