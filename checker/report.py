"""Tables and CSV export."""
import pandas as pd

from . import config


def _safe(value):
    """Stop spreadsheet programs from running document text as a formula."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _round(value):
    return None if value is None else round(value, 4)


def matches_frame(result) -> pd.DataFrame:
    return pd.DataFrame([{
        "Category": m.category,
        "Cosine similarity": _round(m.cosine),
        "Word overlap": _round(m.overlap),
        "Suspect sentence no.": m.suspect.index,
        "Suspect paragraph": m.suspect.paragraph,
        "Suspect sentence": m.suspect.text,
        "Original sentence no.": m.original.index,
        "Original paragraph": m.original.paragraph,
        "Closest original sentence": m.original.text,
        "Caution": m.caution,
    } for m in result.matches])


def passages_frame(result) -> pd.DataFrame:
    columns = ["Cosine similarity", "Suspect sentences", "Suspect passage",
               "Original sentences", "Original passage"]
    return pd.DataFrame([[
        _round(p.cosine), "{} to {}".format(*p.suspect_range), p.suspect_text,
        "{} to {}".format(*p.original_range), p.original_text,
    ] for p in result.passages], columns=columns)


def summary_frame(result, original_name, suspect_name) -> pd.DataFrame:
    s = result.summary
    rows = [
        ("Original document", original_name),
        ("Suspect document", suspect_name),
        ("Model", config.MODEL_NAME),
        ("Original sentences analysed", s["original_sentences"]),
        ("Suspect sentences analysed", s["suspect_sentences"]),
    ]
    rows += [(f"{c} (suspect sentences)", s["counts"][c]) for c in config.CATEGORIES]
    rows += [
        ("Suspect sentences with a match (%)", round(s["matched_sentence_pct"], 1)),
        ("Suspect words in matched sentences (%)", round(s["matched_word_pct"], 1)),
        ("Original sentences used as a best match (%)",
         round(s["original_coverage_pct"], 1)),
        ("Mean best cosine similarity", round(s["mean_best_cosine"], 4)),
    ]
    rows += [(f"Setting: {k}", v) for k, v in result.settings.as_dict().items()]
    rows += [("Warning", w) for w in result.warnings]
    rows.append(("Disclaimer", config.DISCLAIMER))
    return pd.DataFrame(rows, columns=["Item", "Value"])


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    # utf-8-sig so that Excel shows non-English characters correctly.
    return frame.apply(lambda col: col.map(_safe)).to_csv(index=False).encode("utf-8-sig")
