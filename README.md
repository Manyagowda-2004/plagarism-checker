# AI-Based Semantic Plagiarism Checker

Compares a suspected `.docx` document with one original `.docx` document using
Sentence-BERT (`all-MiniLM-L6-v2`) and cosine similarity.

> **Similarity is not proof of plagiarism.** A person must review each match.

## Run it in VS Code

You need Python 3.10 or newer, VS Code with the Microsoft **Python** extension,
and an internet connection for installation and the first model download.

1. Unzip the project. In VS Code: **File > Open Folder** and pick `semantic_plagiarism_checker`.
2. Open a terminal (**Terminal > New Terminal**).
3. Create and activate a virtual environment.

   Windows (PowerShell):

       python -m venv .venv
       .venv\Scripts\Activate.ps1

   If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`, then retry.

   macOS / Linux:

       python3 -m venv .venv
       source .venv/bin/activate

4. **Ctrl+Shift+P > Python: Select Interpreter** and choose the one in `.venv`.
5. Install (PyTorch is a large download):

       python -m pip install --upgrade pip
       pip install -r requirements.txt

6. Check the installation and the real model:

       python -m pytest -v
       python run_sample.py

7. Start the web app (HTML, CSS and JavaScript interface):

       python server.py

   Open http://127.0.0.1:8000, upload `sample_documents/original.docx` and
   `sample_documents/suspect.docx`, and press **Compare documents**.
   You can also press F5 and choose "Run web app".
   The earlier Streamlit interface still works: `streamlit run app.py`.

## How it works

1. **Extract**: paragraphs and table cells, in reading order (python-docx).
2. **Preprocess**: Unicode and whitespace cleanup, rule-based sentence splitting,
   skipping of very short fragments. Case and punctuation are kept for the model.
3. **Embed**: each sentence becomes a 384-number vector.
4. **Compare**: cosine similarity between every suspect and original sentence; the
   closest original sentence is kept.
5. **Passages**: the same comparison on sliding windows of consecutive sentences.

| Category (checked in this order) | Rule (default settings) |
|---|---|
| Exact match | Same words, ignoring case, spacing and most punctuation |
| No match above threshold | cosine < 0.60 |
| Near-verbatim | word-sequence overlap >= 0.80 |
| Possible paraphrase | cosine >= 0.75 |
| Semantically similar | cosine >= 0.60 |

These thresholds are **uncalibrated heuristics**. Before using them for decisions,
label example pairs from your own field and tune the sliders against them.

## LLM + RAG review

Sentence-BERT retrieves the 3 closest original sentences for each suspect sentence,
then a Cohere LLM picks the closest one and judges it (paraphrase, similar or none).
Exact and near-verbatim matches are not sent. If Cohere fails or hits its limit, the
similarity-only result is kept and a warning says so. Passages use similarity only.

Put your key in a file named `.env` beside `server.py`:

    COHERE_API_KEY=your-key

## Report figures

- **Suspect sentences matched**: share of suspect sentences in any matched category.
- **Suspect words in matches**: the same, weighted by words.
- **Original coverage**: share of original sentences that served as a matched source.
- **Mean best cosine**: average of each suspect sentence's highest score. It is not
  a "percentage plagiarised".

CSV downloads: sentence matches, summary (with settings and disclaimer), passages.

## Limitations

- Compares only the two uploaded files. It does not search the web or any database.
- Does not recognise quotations or citations, so properly cited text is still flagged.
- Embeddings can score opposite statements as similar. "Negation differs" and
  "numbers differ" flags are simple English word checks and miss many cases.
- The model is mainly for English. Results for other languages are unreliable.
- Long inputs (over 256 word pieces) are truncated by the model; the app warns.
- Headers, footers, footnotes, comments, text boxes, images and equations are not read.
- Sentence splitting is rule based and can make mistakes.
- Limits: 10 MB per file, 5,000 sentences per document.

## Privacy

Embeddings run on your computer (Sentence-BERT is downloaded from Hugging Face once).
**When `COHERE_API_KEY` is set in `.env`, suspect sentences under review and the closest
original sentences are sent to Cohere.** Remove the key to stay fully local. Streamlit usage statistics are disabled.

## Files

    server.py               local web server and JSON API
    web/index.html          page structure
    web/style.css           styling
    web/script.js           upload, results, CSV downloads
    app.py                  optional Streamlit interface
    checker/config.py       thresholds, categories, disclaimer
    checker/extraction.py   .docx reading
    checker/preprocessing.py cleaning and sentence splitting
    checker/embeddings.py   Sentence-BERT
    checker/comparison.py   cosine similarity, classification, summary
    checker/report.py       tables and CSV
    make_samples.py         creates the sample documents
    run_sample.py           real-model run on the samples
    tests/                  logic tests (stub vectors) and a real-model test

## Troubleshooting

- **Model download fails**: check internet, proxy or firewall access to huggingface.co.
- **`streamlit` not recognised**: activate `.venv`, or run `python -m streamlit run app.py`.
- **PyTorch will not install**: use a 64-bit Python version that PyTorch supports
  (see pytorch.org).
