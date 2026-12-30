"""Streamlit interface. Run with: streamlit run app.py"""
import hashlib

import streamlit as st

from checker import config, report
from checker.comparison import compare
from checker.embeddings import SentenceBertEncoder
from checker.extraction import DocumentError, extract_paragraphs
from checker.llm import CohereReviewer

st.set_page_config(page_title="Semantic Plagiarism Checker", page_icon="🔎",
                   layout="wide")


@st.cache_resource(show_spinner="Loading Sentence-BERT (first run downloads the model)...")
def load_encoder():
    return SentenceBertEncoder()


def sidebar_settings() -> config.Settings:
    d = config.Settings()
    with st.sidebar:
        st.header("Settings")
        semantic = st.slider("Semantic similarity threshold", 0.30, 0.95,
                             d.semantic_threshold, 0.01)
        paraphrase = st.slider("Paraphrase threshold", 0.30, 0.99,
                               d.paraphrase_threshold, 0.01)
        overlap = st.slider("Near-verbatim word overlap", 0.50, 1.00,
                            d.near_verbatim_overlap, 0.01)
        passage = st.slider("Passage threshold", 0.30, 0.99, d.passage_threshold, 0.01)
        size = st.slider("Sentences per passage", 2, 6, d.passage_size)
        min_words = st.slider("Minimum words per sentence", 1, 10, d.min_words)
        st.caption("Thresholds are uncalibrated starting points. "
                   "Changing them changes the categories.")
    if paraphrase < semantic:
        st.sidebar.error("Paraphrase threshold cannot be below the semantic threshold.")
        st.stop()
    return config.Settings(semantic, paraphrase, overlap, passage, size, min_words)


def show_overview(result):
    s = result.summary
    a, b, c, d = st.columns(4)
    a.metric("Suspect sentences matched", f"{s['matched_sentence_pct']:.1f}%")
    b.metric("Suspect words in matches", f"{s['matched_word_pct']:.1f}%")
    c.metric("Original coverage", f"{s['original_coverage_pct']:.1f}%")
    d.metric("Mean best cosine", f"{s['mean_best_cosine']:.3f}")
    st.caption("These describe textual similarity. None is a probability of plagiarism.")

    st.subheader("Breakdown of suspect sentences")
    for category in config.CATEGORIES:
        count, pct = s["counts"][category], s["percentages"][category]
        st.progress(min(pct / 100, 1.0), text=f"{category}: {count} ({pct:.1f}%)")
    for warning in result.warnings:
        st.info(warning)


def show_matches(result):
    chosen = st.multiselect("Show categories", config.CATEGORIES,
                            default=list(config.MATCHED))
    shown = [m for m in result.matches if m.category in chosen]
    if not shown:
        st.write("No sentences in the selected categories.")
        return
    per_page = 20
    pages = (len(shown) - 1) // per_page + 1
    page = st.number_input("Page", 1, pages, 1) if pages > 1 else 1
    for m in shown[(page - 1) * per_page:page * per_page]:
        with st.container(border=True):
            st.markdown(f"**{m.category}** · cosine `{m.cosine:.3f}` · "
                        f"word overlap `{m.overlap:.0%}`")
            left, right = st.columns(2)
            # st.text keeps document content from being read as Markdown/HTML.
            left.caption(f"Suspect: sentence {m.suspect.index}, "
                         f"paragraph {m.suspect.paragraph}")
            left.text(m.suspect.text)
            label = ("Closest original (below threshold)"
                     if m.category == config.NO_MATCH else "Original")
            right.caption(f"{label}: sentence {m.original.index}, "
                          f"paragraph {m.original.paragraph}")
            right.text(m.original.text)
            if m.caution:
                st.warning(f"Check meaning carefully: {m.caution}.")


def show_passages(result):
    if not result.passages:
        st.write("No passages reached the passage threshold "
                 "(each document needs at least two sentences).")
        return
    for p in result.passages:
        title = (f"Suspect sentences {p.suspect_range[0]}-{p.suspect_range[1]} ↔ "
                 f"original {p.original_range[0]}-{p.original_range[1]} · "
                 f"cosine {p.cosine:.3f}")
        with st.expander(title):
            left, right = st.columns(2)
            left.caption("Suspect passage")
            left.text(p.suspect_text)
            right.caption("Original passage")
            right.text(p.original_text)


def show_report(result, names):
    summary = report.summary_frame(result, *names)
    st.dataframe(summary.astype(str), hide_index=True)
    st.subheader("All sentence comparisons")
    details = report.matches_frame(result)
    st.dataframe(details, hide_index=True)
    a, b, c = st.columns(3)
    a.download_button("Download sentence report (CSV)", report.to_csv_bytes(details),
                      "sentence_matches.csv", "text/csv")
    b.download_button("Download summary (CSV)", report.to_csv_bytes(summary),
                      "summary.csv", "text/csv")
    c.download_button("Download passages (CSV)",
                      report.to_csv_bytes(report.passages_frame(result)),
                      "passages.csv", "text/csv")


def main():
    st.title("🔎 AI-Based Semantic Plagiarism Checker")
    st.write("Compare two Word documents using Sentence-BERT and cosine similarity.")
    st.warning(config.DISCLAIMER)
    settings = sidebar_settings()

    left, right = st.columns(2)
    original = left.file_uploader("Original document (.docx)", type=["docx"])
    suspect = right.file_uploader("Suspected document (.docx)", type=["docx"])
    if not (original and suspect):
        st.info("Upload both documents to begin.")
        return

    data = original.getvalue(), suspect.getvalue()
    # Results are shown only while they match the current files and settings.
    signature = (tuple(hashlib.sha256(d).hexdigest() for d in data), settings,
                 original.name, suspect.name)

    if st.button("Compare documents", type="primary"):
        st.session_state.pop("analysis", None)
        try:
            paragraphs = []
            for name, blob in zip((original.name, suspect.name), data):
                try:
                    paragraphs.append(extract_paragraphs(blob))
                except DocumentError as exc:
                    st.error(f"{name}: {exc}")
                    return
            encoder = load_encoder()
            with st.spinner("Comparing sentences and passages..."):
                result = compare(*paragraphs, encoder, settings,
                                 CohereReviewer.from_env())
            st.session_state["analysis"] = signature, result
        except ValueError as exc:
            st.error(str(exc))
            return
        except (ImportError, OSError) as exc:
            st.error("Could not load Sentence-BERT. Check that requirements are "
                     "installed and that the first run has internet access.")
            st.exception(exc)
            return

    saved = st.session_state.get("analysis")
    if not saved or saved[0] != signature:
        st.info("Press **Compare documents** to analyse the current files and settings.")
        return

    result = saved[1]
    tabs = st.tabs(["Overview", "Sentence matches", "Similar passages", "Report & CSV"])
    with tabs[0]:
        show_overview(result)
    with tabs[1]:
        show_matches(result)
    with tabs[2]:
        show_passages(result)
    with tabs[3]:
        show_report(result, (original.name, suspect.name))


if __name__ == "__main__":
    main()
