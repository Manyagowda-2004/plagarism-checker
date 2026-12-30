"""Logic tests. They do NOT measure Sentence-BERT's accuracy.

StubEncoder returns hand-chosen vectors so that thresholds and bookkeeping can be
checked exactly. It is never used by the application.
"""
import io

import numpy as np
import pytest
from docx import Document

from checker import config, report
from checker.comparison import cautions, classify, compare, cosine_matrix
from checker.extraction import DocumentError, extract_paragraphs
from checker.preprocessing import normalize_for_match, split_sentences


class StubEncoder:
    def __init__(self, vectors=None):
        self.vectors = vectors or {}

    def encode(self, texts):
        return np.array([self.vectors.get(t, [0.0, 0.0, 1.0]) for t in texts])


def docx_bytes(build):
    document = Document()
    build(document)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_extraction_keeps_order_and_reads_tables():
    def build(d):
        d.add_paragraph("Before table.")
        table = d.add_table(rows=1, cols=2)
        table.cell(0, 0).merge(table.cell(0, 1)).text = "Merged cell."
        d.add_paragraph("After table.")

    assert extract_paragraphs(docx_bytes(build)) == [
        "Before table.", "Merged cell.", "After table."]


@pytest.mark.parametrize("data", [b"not a word file", docx_bytes(lambda d: None)],
                         ids=["corrupt", "empty"])
def test_bad_or_empty_documents_are_rejected(data):
    with pytest.raises(DocumentError):
        extract_paragraphs(data)


def test_sentence_splitting():
    text = "Dr. A. Rao measured 3.5 litres, e.g. in June. Was it enough? Yes!"
    assert split_sentences(text) == [
        "Dr. A. Rao measured 3.5 litres, e.g. in June.", "Was it enough?", "Yes!"]


def test_normalisation():
    assert normalize_for_match("The  Tank, is FULL!") == "the tank is full"
    assert normalize_for_match("It fell -5%") != normalize_for_match("It fell 5%")
    assert normalize_for_match("पानी") == "पानी"  # vowel signs preserved


def test_cosine_matrix():
    got = cosine_matrix([[1, 0]], [[2, 0], [0, 3], [1, 1], [0, 0]])
    assert got[0] == pytest.approx([1, 0, 2 ** -0.5, 0], abs=1e-6)


@pytest.mark.parametrize("cosine,overlap,expected", [
    (0.59, 0.95, config.NO_MATCH),
    (0.65, 0.20, config.SEMANTIC),
    (0.80, 0.20, config.PARAPHRASE),
    (0.80, 0.90, config.NEAR_VERBATIM),
])
def test_classification(cosine, overlap, expected):
    assert classify(cosine, overlap, config.Settings()) == expected


def test_cautions():
    assert cautions("Tanks must be covered.", "Tanks must not be covered.") == "negation differs"
    assert cautions("It rose 5 percent.", "It rose 50 percent.") == "numbers differ"


def test_compare_end_to_end_with_stub_vectors():
    copied = "Water is stored in a covered tank."
    source = "Gutters should be cleaned every month."
    reworded = "Clear out the roof channels monthly."
    other = "The team won the final match."
    encoder = StubEncoder({copied: [1, 0, 0], source: [0, 1, 0],
                           reworded: [0, 0.9, np.sqrt(0.19)], other: [-1, 0, 0]})
    result = compare([copied, source], [copied.upper(), reworded, other, "Short one."],
                     StubEncoder({**encoder.vectors, copied.upper(): [1, 0, 0]}))
    assert [m.category for m in result.matches] == [
        config.EXACT, config.PARAPHRASE, config.NO_MATCH]
    assert result.summary["matched_sentence_pct"] == pytest.approx(200 / 3)
    assert result.summary["original_coverage_pct"] == 100
    assert result.summary["skipped_suspect"] == 1


def test_passages_found_and_not_overlapping():
    sentences = [f"This is test sentence number {i}." for i in range(6)]
    result = compare(sentences, sentences, StubEncoder())
    covered = [i for p in result.passages for i in range(p.suspect_range[0],
                                                         p.suspect_range[1] + 1)]
    assert covered and len(covered) == len(set(covered))


def test_empty_after_filtering():
    with pytest.raises(ValueError):
        compare(["Title"], ["This sentence is long enough."], StubEncoder())


def test_csv_blocks_formulas():
    text = "=HYPERLINK a b c d"
    result = compare([text], [text], StubEncoder())
    csv = report.to_csv_bytes(report.matches_frame(result)).decode("utf-8-sig")
    assert "'=HYPERLINK" in csv
    summary = report.summary_frame(result, "a.docx", "b.docx")
    assert config.DISCLAIMER in summary["Value"].tolist()
    assert report.passages_frame(result).empty


def test_invalid_settings():
    with pytest.raises(ValueError):
        config.Settings(semantic_threshold=0.9, paraphrase_threshold=0.5)


def test_llm_review_updates_match_and_survives_failure():
    source, reworded = "Gutters should be cleaned every month.", "Clear out the roof channels monthly."
    encoder = StubEncoder({source: [0, 1, 0], reworded: [0, 0.65, 0.76]})

    class Good:
        def review(self, items):
            return {i["id"]: {"candidate": 1, "verdict": "paraphrase", "reason": "Same advice."}
                    for i in items}

    class Bad:
        def review(self, items):
            raise OSError("offline")

    good = compare([source], [reworded], encoder, reviewer=Good())
    assert good.matches[0].category == config.PARAPHRASE
    assert good.matches[0].caution == "AI review: Same advice"
    bad = compare([source], [reworded], encoder, reviewer=Bad())
    assert bad.matches[0].category == config.SEMANTIC
    assert any("could not be reached" in w for w in bad.warnings)
