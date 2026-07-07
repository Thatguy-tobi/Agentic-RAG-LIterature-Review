"""Text sanitization between PDF extraction and every downstream consumer.

GROBID output carries PDF artifacts: hyphenation split across line breaks
("com- plementarity"), stray bullet glyphs, typographic ligatures, control
characters, and irregular whitespace. Left uncleaned, these degrade the
embeddings (worse recall), confuse the cross-encoder, bloat prompts, and can
make small LLMs emit empty or degenerate output. All extractor text passes
through :func:`clean_text` exactly once, at extraction time, so the processed
JSON, the vector index, the prompts, and any future training data all see the
same sanitized form.
"""

from __future__ import annotations

import re
import unicodedata

# Typographic ligatures and lookalike punctuation PDFs commonly embed.
_REPLACEMENTS = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    " ": " ",
    "•": " ",  # bullet
    "▪": " ",
    "●": " ",
    "⁃": " ",
}

# "word- continuation" produced by line-break hyphenation. Only join when the
# continuation starts lowercase, so legitimate hyphenated compounds followed by
# a new sentence/proper noun ("state-of-the-art. However") are left alone.
_HYPHEN_BREAK = re.compile(r"(\w)-\s+([a-z])")

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE = re.compile(r"\s+")


def clean_text(value: str | None) -> str:
    """Return sanitized text safe for embedding, ranking, and prompting."""

    if not value:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    for bad, good in _REPLACEMENTS.items():
        text = text.replace(bad, good)
    text = _CONTROL_CHARS.sub(" ", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()
