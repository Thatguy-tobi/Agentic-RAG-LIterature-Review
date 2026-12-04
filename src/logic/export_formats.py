"""Export an answer + its sources as a literature-review document or BibTeX.

The sources already carry a pre-formatted `reference` (in the citation style the
answer used) and an in-text `citation`, so exporting is just assembling the
answer text with a References section. Four formats are supported and the user
picks at download time:

- md   : Markdown (no dependencies; opens in Word, converts anywhere)
- html : a standalone styled page that prints cleanly to PDF from the browser
- bib  : BibTeX entries for citation managers / LaTeX
- docx : a Word document (requires the optional python-docx package)
"""

from __future__ import annotations

import html as html_lib
import re
from io import BytesIO
from typing import Any

from src.logic.citations import parse_authors

DOCX_MIMETYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _reference_line(source: dict[str, Any]) -> str:
    """Best-effort reference text for one source."""

    reference = (source.get("reference") or "").strip()
    if reference:
        return reference
    title = source.get("title") or "Untitled"
    year = source.get("year") or "n.d."
    return f"{source.get('authors') or 'Anonymous'} ({year}). {title}."


def build_markdown(question: str, answer: str, sources: list[dict[str, Any]]) -> str:
    lines = ["# Literature Review", ""]
    if question:
        lines += [f"> Query: {question}", ""]
    lines += [answer.strip(), "", "## References", ""]
    for index, source in enumerate(sources, start=1):
        lines.append(f"{index}. {_reference_line(source)}")
    return "\n".join(lines) + "\n"


def build_html(question: str, answer: str, sources: list[dict[str, Any]]) -> str:
    references = "\n".join(f"<li>{html_lib.escape(_reference_line(s))}</li>" for s in sources)
    # Preserve answer line breaks without trusting any markup in it.
    answer_html = html_lib.escape(answer.strip()).replace("\n", "<br>\n")
    query_html = f"<p class='query'>Query: {html_lib.escape(question)}</p>" if question else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Literature Review</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; max-width: 760px; margin: 40px auto; padding: 0 20px; line-height: 1.6; color: #1b1b18; }}
  h1 {{ font-size: 1.8rem; }}
  .query {{ color: #555; font-style: italic; }}
  ol {{ padding-left: 1.2rem; }}
  li {{ margin-bottom: 6px; }}
  @media print {{ body {{ margin: 0; }} }}
</style>
</head>
<body>
<h1>Literature Review</h1>
{query_html}
<div class="answer">{answer_html}</div>
<h2>References</h2>
<ol>
{references}
</ol>
</body>
</html>
"""


def _bibtex_key(source: dict[str, Any], index: int) -> str:
    authors = parse_authors(source.get("authors"))
    surname = ""
    if authors:
        first = authors[0]
        surname = first.split(",")[0] if "," in first else first.split()[-1]
    surname = re.sub(r"[^A-Za-z]", "", surname).lower() or "ref"
    year = re.sub(r"[^0-9]", "", str(source.get("year") or "")) or "nd"
    return f"{surname}{year}_{index}"


def build_bibtex(sources: list[dict[str, Any]]) -> str:
    entries = []
    for index, source in enumerate(sources, start=1):
        authors = parse_authors(source.get("authors"))
        author_field = " and ".join(authors) if authors else "Anonymous"
        title = source.get("title") or "Untitled"
        year = re.sub(r"[^0-9]", "", str(source.get("year") or ""))
        fields = [f"  title = {{{title}}}", f"  author = {{{author_field}}}"]
        if year:
            fields.append(f"  year = {{{year}}}")
        entries.append("@article{" + _bibtex_key(source, index) + ",\n" + ",\n".join(fields) + "\n}")
    return "\n\n".join(entries) + ("\n" if entries else "")


def build_docx(question: str, answer: str, sources: list[dict[str, Any]]) -> bytes:
    # Imported lazily so the rest of the app works without python-docx installed.
    from docx import Document

    document = Document()
    document.add_heading("Literature Review", level=0)
    if question:
        # Italic is a run-level property, not a paragraph one, so add a run and
        # italicise that (setting .italic on the paragraph is a silent no-op).
        query_paragraph = document.add_paragraph()
        query_paragraph.add_run(f"Query: {question}").italic = True
    for paragraph in answer.strip().split("\n\n"):
        document.add_paragraph(paragraph.strip())
    document.add_heading("References", level=1)
    for source in sources:
        document.add_paragraph(_reference_line(source), style="List Number")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def export_document(
    fmt: str,
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
) -> tuple[bytes, str, str]:
    """Return (content_bytes, mimetype, filename) for the requested format."""

    fmt = (fmt or "md").lower()
    if fmt == "md":
        return build_markdown(question, answer, sources).encode("utf-8"), "text/markdown", "literature_review.md"
    if fmt == "html":
        return build_html(question, answer, sources).encode("utf-8"), "text/html", "literature_review.html"
    if fmt == "bib":
        return build_bibtex(sources).encode("utf-8"), "application/x-bibtex", "sources.bib"
    if fmt == "docx":
        return build_docx(question, answer, sources), DOCX_MIMETYPE, "literature_review.docx"
    raise ValueError(f"Unknown export format: {fmt}")
