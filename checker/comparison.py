"""Match suspect sentences and passages against the original."""
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from . import config, llm
from .preprocessing import Sentence, prepare, tokenize

_NEGATIONS = {"not", "no", "never", "none", "neither", "nor", "without", "cannot"}


@dataclass
class Match:
    suspect: Sentence
    original: Sentence | None
    cosine: float | None
    overlap: float | None
    category: str
    caution: str = ""


@dataclass
class Passage:
    suspect_range: tuple[int, int]
    original_range: tuple[int, int]
    suspect_text: str
    original_text: str
    cosine: float


@dataclass
class Result:
    matches: list[Match]
    passages: list[Passage]
    summary: dict
    warnings: list[str]
    settings: config.Settings


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """cos(a_i, b_j) = a_i . b_j / (|a_i| |b_j|), for all pairs."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return np.clip(a @ b.T, -1.0, 1.0)


def word_overlap(a: str, b: str) -> float:
    return SequenceMatcher(None, tokenize(a), tokenize(b), autojunk=False).ratio()


def classify(cosine: float, overlap: float, s: config.Settings) -> str:
    """Category for a pair that is not an exact match."""
    if cosine < s.semantic_threshold:
        return config.NO_MATCH
    if overlap >= s.near_verbatim_overlap:
        return config.NEAR_VERBATIM
    if cosine >= s.paraphrase_threshold:
        return config.PARAPHRASE
    return config.SEMANTIC


def cautions(a: str, b: str) -> str:
    """Flag differences that embeddings often score as 'similar' anyway."""
    ta, tb = tokenize(a), tokenize(b)
    notes = []
    neg = lambda t: any(w in _NEGATIONS or w.endswith("n't") for w in t)
    if neg(ta) != neg(tb):
        notes.append("negation differs")
    nums = lambda t: Counter(w for w in t if any(c.isdigit() for c in w))
    if nums(ta) != nums(tb):
        notes.append("numbers differ")
    return "; ".join(notes)


def _match_sentences(original, suspect, encoder, s, candidates):
    by_key = {}
    for sentence in original:
        by_key.setdefault(sentence.key, sentence)

    matrix = cosine_matrix(encoder.encode([x.text for x in suspect]),
                           encoder.encode([x.text for x in original]))
    matches = []
    for i, sentence in enumerate(suspect):
        if sentence.key in by_key:
            source = by_key[sentence.key]
            cosine = float(matrix[i, source.index - 1])
            matches.append(Match(sentence, source, cosine, 1.0, config.EXACT))
            continue
        top = np.argsort(-matrix[i], kind="stable")[:llm.TOP_K]  # retrieval step
        candidates[sentence.index] = [(original[k], float(matrix[i, k])) for k in top]
        j = int(top[0])
        cosine = float(matrix[i, j])
        source = original[j]
        overlap = word_overlap(sentence.text, source.text)
        category = classify(cosine, overlap, s)
        caution = "" if category == config.NO_MATCH else cautions(sentence.text,
                                                                  source.text)
        # The closest sentence is kept even below threshold, for inspection.
        matches.append(Match(sentence, source, cosine, overlap, category, caution))
    return matches


def _review(matches, candidates, reviewer, s):
    """LLM step of RAG: judge each suspect sentence against what was retrieved.

    Returns a warning message. Matches keep their embedding result if a call fails.
    """
    floor = max(s.semantic_threshold - llm.MARGIN, 0)
    todo = [(n, m) for n, m in enumerate(matches)
            if m.category not in (config.EXACT, config.NEAR_VERBATIM)
            and m.cosine >= floor]
    done, problem = 0, ""
    for start in range(0, len(todo), llm.BATCH)[:llm.MAX_REQUESTS]:
        batch = todo[start:start + llm.BATCH]
        items = [{"id": n, "suspect": m.suspect.text, "candidates": [
            {"candidate": c, "text": o.text}
            for c, (o, _) in enumerate(candidates[m.suspect.index], start=1)]}
            for n, m in batch]
        try:
            verdicts = reviewer.review(items)
        except Exception as exc:  # any failure falls back to embedding results
            problem = llm.explain(exc)
            break
        for n, m in batch:
            try:
                verdict = verdicts[n]
                category = llm._VERDICTS[verdict["verdict"]]
                number = int(verdict["candidate"])
                if number < 1:
                    continue
                source, cosine = candidates[m.suspect.index][number - 1]
                reason = str(verdict.get("reason", ""))[:200].strip().rstrip(".")
            except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                continue
            m.original, m.cosine, m.category = source, cosine, category
            m.overlap = word_overlap(m.suspect.text, source.text)
            m.caution = ""
            if category != config.NO_MATCH:
                notes = [cautions(m.suspect.text, source.text),
                         f"AI review: {reason}" if reason else ""]
                m.caution = "; ".join(x for x in notes if x)
            done += 1
    message = f"LLM (RAG) review checked {done} of {len(todo)} candidate sentence(s)."
    if problem:
        message += f" Stopped because {problem}; the rest use similarity scores only."
    return message


def _windows(sentences, size):
    size = min(size, len(sentences))
    return [sentences[i:i + size] for i in range(len(sentences) - size + 1)]


def _join(window):
    return " ".join(x.text for x in window)


def _match_passages(original, suspect, encoder, s):
    """Compare sliding windows of sentences; report non-overlapping suspect hits."""
    if len(original) < 2 or len(suspect) < 2:
        return [], []
    o_windows = _windows(original, s.passage_size)
    q_windows = _windows(suspect, s.passage_size)
    o_texts = [_join(w) for w in o_windows]
    q_texts = [_join(w) for w in q_windows]
    matrix = cosine_matrix(encoder.encode(q_texts), encoder.encode(o_texts))

    best = matrix.argmax(axis=1)
    order = sorted(range(len(q_windows)), key=lambda i: -matrix[i, best[i]])
    used, passages = set(), []
    for i in order:
        score = float(matrix[i, best[i]])
        if score < s.passage_threshold:
            break
        ids = {x.index for x in q_windows[i]}
        if ids & used:
            continue
        used |= ids
        o = o_windows[best[i]]
        passages.append(Passage(
            (q_windows[i][0].index, q_windows[i][-1].index),
            (o[0].index, o[-1].index), q_texts[i], o_texts[best[i]], score))
    passages.sort(key=lambda p: p.suspect_range)
    return passages, o_texts + q_texts


def summarize(matches, original_count):
    words = [len(tokenize(m.suspect.text)) for m in matches]
    total_words = sum(words)
    counts = Counter(m.category for m in matches)
    matched = [m for m in matches if m.category != config.NO_MATCH]
    return {
        "original_sentences": original_count,
        "suspect_sentences": len(matches),
        "counts": {c: counts[c] for c in config.CATEGORIES},
        "percentages": {c: 100 * counts[c] / len(matches) for c in config.CATEGORIES},
        "matched_sentence_pct": 100 * len(matched) / len(matches),
        "matched_word_pct": 100 * sum(
            w for w, m in zip(words, matches) if m.category != config.NO_MATCH
        ) / total_words,
        "original_coverage_pct": 100 * len({m.original.index for m in matched})
        / original_count,
        "mean_best_cosine": float(np.mean([m.cosine for m in matches])),
    }


def compare(original_paragraphs, suspect_paragraphs, encoder,
            settings: config.Settings | None = None, reviewer=None) -> Result:
    """Run the whole comparison. `encoder` needs .encode(list[str]) -> 2-D array."""
    s = settings or config.Settings()
    original, o_skipped = prepare(original_paragraphs, s.min_words)
    suspect, q_skipped = prepare(suspect_paragraphs, s.min_words)
    for name, items in (("original", original), ("suspect", suspect)):
        if not items:
            raise ValueError(f"The {name} document has no sentence with at least "
                             f"{s.min_words} words.")
        if len(items) > config.MAX_SENTENCES:
            raise ValueError(f"The {name} document has more than "
                             f"{config.MAX_SENTENCES} sentences.")

    candidates = {}
    matches = _match_sentences(original, suspect, encoder, s, candidates)
    passages, passage_texts = _match_passages(original, suspect, encoder, s)

    warnings = []
    if o_skipped or q_skipped:
        warnings.append(f"Skipped fragments under {s.min_words} words: "
                        f"{o_skipped} in the original, {q_skipped} in the suspect.")
    if reviewer:
        warnings.append(_review(matches, candidates, reviewer, s))
    else:
        warnings.append("LLM review is off: no COHERE_API_KEY found.")
    counter = getattr(encoder, "count_truncated", None)
    if counter:
        cut = counter([x.text for x in original + suspect] + passage_texts)
        if cut:
            warnings.append(f"{cut} sentence(s) or passage(s) exceed the model's input "
                            "limit; their ends were ignored in semantic scoring.")

    summary = summarize(matches, len(original))
    summary["skipped_original"] = o_skipped
    summary["skipped_suspect"] = q_skipped
    return Result(matches, passages, summary, warnings, s)
