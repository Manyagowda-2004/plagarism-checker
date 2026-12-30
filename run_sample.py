"""Run the REAL model on the sample documents and print what it returns."""
from pathlib import Path

from checker import report
from checker.comparison import compare
from checker.embeddings import SentenceBertEncoder
from checker.extraction import extract_paragraphs
from make_samples import SUSPECT

root = Path(__file__).parent
docs = [extract_paragraphs((root / "sample_documents" / n).read_bytes())
        for n in ("original.docx", "suspect.docx")]
result = compare(*docs, SentenceBertEncoder())

for (intended, _), m in zip(SUSPECT, result.matches):
    print(f"\n[written as: {intended}] -> {m.category}, cosine {m.cosine:.3f}"
          f"{' (' + m.caution + ')' if m.caution else ''}")
    print("  suspect :", m.suspect.text)
    print("  original:", m.original.text)

print("\nSimilar passages:", len(result.passages))
out = root / "sample_report.csv"
out.write_bytes(report.to_csv_bytes(report.matches_frame(result)))
print("CSV written to", out)
