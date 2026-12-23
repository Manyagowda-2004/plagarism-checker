"""Local web server for the HTML/CSS/JavaScript interface.

Run: python server.py    then open http://127.0.0.1:8000
Uses only the Python standard library for HTTP. It is meant for use on your own
computer; do not expose it to the internet.
"""
import base64
import hmac
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from checker import config, report
from checker.comparison import compare
from checker.embeddings import CohereEncoder, SentenceBertEncoder
from checker.extraction import DocumentError, extract_file
from checker.llm import CohereReviewer

# Render sets PORT and RENDER_EXTERNAL_HOSTNAME; without them the app stays local.
PUBLIC_HOST = os.environ.get("RENDER_EXTERNAL_HOSTNAME", "")
HOST = "0.0.0.0" if PUBLIC_HOST else "127.0.0.1"
PORT = int(os.environ.get("PORT", 8000))
PASSWORD = os.environ.get("APP_PASSWORD", "")
USE_COHERE = os.environ.get("EMBEDDINGS") == "cohere"
WEB = Path(__file__).parent / "web"
STATIC = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/script.js": ("script.js", "text/javascript"),
}
MAX_BODY = 28 * 1024 * 1024  # two 10 MB files as base64, plus settings

_encoder = None
_lock = threading.Lock()  # one comparison at a time


def get_encoder():
    global _encoder
    if _encoder is None:
        _encoder = (CohereEncoder(os.environ["COHERE_API_KEY"]) if USE_COHERE
                    else SentenceBertEncoder())
    return _encoder


def analyse(payload):
    """Turn the browser's JSON request into the JSON response."""
    try:
        names, paragraphs = [], []
        for key in ("original", "suspect"):
            name = str(payload[key]["name"])
            data = base64.b64decode(payload[key]["data"], validate=True)
            try:
                paragraphs.append(extract_file(name, data))
            except DocumentError as exc:
                raise ValueError(f"{name}: {exc}") from exc
            names.append(name)

        values = config.Settings().as_dict()
        for key, value in payload.get("settings", {}).items():
            if key in values:
                values[key] = type(values[key])(value)
        settings = config.Settings(**values)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid request.") from exc

    with _lock:
        result = compare(*paragraphs, get_encoder(), settings,
                         CohereReviewer.from_env())

    def side(sentence):
        return {"number": sentence.index, "paragraph": sentence.paragraph,
                "text": sentence.text}

    def csv(frame):
        return report.to_csv_bytes(frame).decode("utf-8")

    return {
        "summary": result.summary,
        "warnings": result.warnings,
        "categories": list(config.CATEGORIES),
        "matches": [{
            "category": m.category, "cosine": m.cosine, "overlap": m.overlap,
            "caution": m.caution, "suspect": side(m.suspect),
            "original": side(m.original),
        } for m in result.matches],
        "passages": [vars(p) for p in result.passages],
        "csv": {
            "sentence_matches.csv": csv(report.matches_frame(result)),
            "summary.csv": csv(report.summary_frame(result, *names).replace(
                config.MODEL_NAME,
                CohereEncoder.MODEL if USE_COHERE else config.MODEL_NAME)),
            "passages.csv": csv(report.passages_frame(result)),
        },
    }


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, content_type="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local_request(self):
        # Rejects other host names pointed at this machine (DNS rebinding).
        host = self.headers.get("Host", "").split(":")[0]
        return host in ("127.0.0.1", "localhost", PUBLIC_HOST)

    def authorised(self):
        """Ask for a password (any user name) when APP_PASSWORD is set."""
        if not PASSWORD:
            return True
        expected = self.headers.get("Authorization", "")
        try:
            given = base64.b64decode(expected.removeprefix("Basic ")).decode()
        except ValueError:
            given = ""
        if hmac.compare_digest(given.partition(":")[2].encode(), PASSWORD.encode()):
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Checker"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def do_GET(self):
        if not self.authorised():
            return
        if not self.local_request() or self.path not in STATIC:
            return self.send(404, {"error": "Not found."})
        name, content_type = STATIC[self.path]
        self.send(200, (WEB / name).read_bytes(), content_type)

    def do_POST(self):
        if not self.authorised():
            return
        if not self.local_request() or self.path != "/api/compare":
            return self.send(404, {"error": "Not found."})
        # Requiring JSON stops other websites from posting here with a plain form.
        if self.headers.get("Content-Type") != "application/json":
            return self.send(415, {"error": "Expected JSON."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                return self.send(413, {"error": "Upload is empty or too large."})
            self.send(200, analyse(json.loads(self.rfile.read(length))))
        except ValueError as exc:
            self.send(400, {"error": str(exc)})
        except (ImportError, OSError) as exc:
            self.log_error("Model error: %r", exc)
            self.send(500, {"error": "Could not get embeddings. Check the "
                                     "requirements, internet, API key and its limits. "
                                     "See the server log for details."})
        except Exception as exc:
            self.log_error("Unexpected error: %r", exc)
            self.send(500, {"error": "Comparison failed. See the terminal."})


if __name__ == "__main__":
    print(f"Open http://{HOST}:{PORT}  (Ctrl+C to stop)")
    try:
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
