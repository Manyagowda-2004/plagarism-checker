"""Read text from .docx, .pdf and .txt files."""
import io
import re
import zipfile

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table

from .config import MAX_FILE_BYTES

_MAX_UNZIPPED_BYTES = 100 * 1024 * 1024


class DocumentError(ValueError):
    """The uploaded file cannot be used."""


def _paragraph_text(paragraph):
    """Visible text, including hyperlinks and tracked insertions.

    Tracked deletions use w:delText and are therefore left out. Text boxes are
    skipped.
    """
    parts = []

    def walk(element):
        for child in element:
            if child.tag == qn("w:t"):
                parts.append(child.text or "")
            elif child.tag in (qn("w:tab"), qn("w:br"), qn("w:cr")):
                parts.append(" ")
            elif child.tag == qn("w:noBreakHyphen"):
                parts.append("-")
            elif child.tag not in (qn("w:drawing"), qn("w:pict"), qn("w:pPr"),
                                   qn("w:rPr"), qn("w:moveFrom"),
                                   qn("w:txbxContent")):
                walk(child)

    walk(paragraph._p)
    return "".join(parts).strip()


def _blocks(container):
    """Yield paragraph texts in reading order, descending into tables."""
    for item in container.iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                seen = []
                for cell in row.cells:
                    if cell._tc in seen:  # merged cells repeat
                        continue
                    seen.append(cell._tc)
                    yield from _blocks(cell)
        else:
            text = _paragraph_text(item)
            if text:
                yield text


def extract_paragraphs(data: bytes) -> list[str]:
    """Return the non-empty paragraphs of a .docx given as bytes.

    Headers, footers, footnotes, comments, text boxes and images are not read.
    """
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError("File is larger than 10 MB.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > _MAX_UNZIPPED_BYTES:
                raise DocumentError("File expands to more than 100 MB.")
        document = Document(io.BytesIO(data))
        paragraphs = list(_blocks(document))
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(
            "Not a readable .docx file. Old .doc and password-protected files "
            "are not supported."
        ) from exc
    if not paragraphs:
        raise DocumentError("No text found. Scanned images are not read (no OCR).")
    return paragraphs


def _split(text: str) -> list[str]:
    """Split on blank lines and join wrapped lines."""
    blocks = re.split(r"\n\s*\n", text)
    return [joined for block in blocks if (joined := " ".join(block.split()))]


def _pdf_paragraphs(data: bytes) -> list[str]:
    from pypdf import PdfReader

    try:
        pages = PdfReader(io.BytesIO(data)).pages
        return [p for page in pages for p in _split(page.extract_text() or "")]
    except Exception as exc:
        raise DocumentError("Not a readable PDF. Password-protected files "
                            "are not supported.") from exc


def _txt_paragraphs(data: bytes) -> list[str]:
    try:
        # Notepad can save UTF-16, which starts with a byte-order mark.
        utf16 = data.startswith((b"\xff\xfe", b"\xfe\xff"))
        text = data.decode("utf-16" if utf16 else "utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    return _split(text)


def extract_file(name: str, data: bytes) -> list[str]:
    """Return the paragraphs of a .docx, .pdf or .txt file."""
    kind = name.lower().rsplit(".", 1)[-1]
    if kind == "docx":
        return extract_paragraphs(data)
    if kind not in ("pdf", "txt"):
        raise DocumentError("Only .docx, .pdf and .txt files are supported.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError("File is larger than 10 MB.")
    paragraphs = _pdf_paragraphs(data) if kind == "pdf" else _txt_paragraphs(data)
    if not paragraphs:
        raise DocumentError("No text found. Scanned images are not read (no OCR).")
    return paragraphs
