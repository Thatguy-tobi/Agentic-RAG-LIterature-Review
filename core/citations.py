"""Multi-style academic citation formatting.

The retrieval layer stores raw bibliographic fields per chunk (authors, year,
title). Different disciplines expect different citation conventions, so this
module converts those raw fields into:

- an *in-text* marker: what appears beside a claim inside the generated answer
  (for example ``(Smith et al., 2023)`` or ``[1]``); and
- a *reference* entry: the fuller line shown in the Sources panel.

Styles fall into two families, which keeps the logic small:

- Author-date: APA, Harvard, Chicago, MLA -> markers built from surnames/year.
- Numeric: IEEE, AMA, Vancouver -> markers built from a per-source index.

Honest scope note for the project defense: publication-grade citations also need
page numbers, volume/issue, and publisher data that GROBID does not reliably
expose per chunk. This module therefore produces correct in-text markers and a
best-effort reference line from the fields we do have.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Style key -> human-readable label shown in the UI dropdown. The key is what
# travels over the API; the label is purely presentational.
SUPPORTED_STYLES: dict[str, str] = {
    "apa": "APA",
    "mla": "MLA",
    "ieee": "IEEE",
    "ama": "AMA",
    "harvard": "Harvard",
    "chicago": "Chicago",
    "vancouver": "Vancouver",
}

DEFAULT_STYLE = "apa"

# Numeric-family styles cite by a running source number rather than author/year.
_NUMERIC_STYLES = {"ieee", "ama", "vancouver"}


def normalize_style(style: str | None) -> str:
    """Return a supported style key, falling back to the default."""

    if not style:
        return DEFAULT_STYLE
    key = str(style).strip().lower()
    return key if key in SUPPORTED_STYLES else DEFAULT_STYLE


def is_numeric_style(style: str | None) -> bool:
    return normalize_style(style) in _NUMERIC_STYLES


@dataclass
class _Name:
    """A parsed personal name split into surname and given parts."""

    surname: str
    given: list[str] = field(default_factory=list)

    @property
    def initials(self) -> str:
        """Period-separated initials, e.g. ['John', 'Q'] -> 'J. Q.'."""

        return " ".join(f"{part[0]}." for part in self.given if part)

    @property
    def initials_compact(self) -> str:
        """Space-free initials used by AMA/Vancouver, e.g. 'JQ'."""

        return "".join(part[0] for part in self.given if part)

    @property
    def full_given(self) -> str:
        return " ".join(self.given)


def _split_name(name: str) -> _Name:
    """Parse a single author string into surname + given parts.

    Handles both "Given Surname" (GROBID's usual output) and "Surname, Given".
    """

    name = name.strip()
    if "," in name:
        surname, _, rest = name.partition(",")
        return _Name(surname.strip(), rest.split())
    parts = name.split()
    if not parts:
        return _Name("", [])
    if len(parts) == 1:
        return _Name(parts[0], [])
    return _Name(parts[-1], parts[:-1])


def parse_authors(value: object) -> list[str]:
    """Accept a list or a semicolon-joined string and return clean author names."""

    if not value:
        return []
    items = value if isinstance(value, list) else str(value).split(";")
    return [item.strip() for item in items if item and str(item).strip()]


def _intext_author_label(names: list[_Name], style: str) -> str:
    """Build the author portion of an author-date in-text citation."""

    surnames = [name.surname for name in names if name.surname]
    if not surnames:
        return "Anonymous"
    # APA uses an ampersand; the others spell out "and".
    joiner = " & " if style in {"apa", "harvard"} else " and "
    if len(surnames) == 1:
        return surnames[0]
    if len(surnames) == 2:
        return joiner.join(surnames)
    return f"{surnames[0]} et al."


def in_text(style: str, authors: object, year: object, index: int) -> str:
    """Return the in-text citation marker for one source."""

    style = normalize_style(style)
    if style in _NUMERIC_STYLES:
        # IEEE/AMA use square brackets; Vancouver uses parentheses.
        return f"[{index}]" if style in {"ieee", "ama"} else f"({index})"

    names = [_split_name(author) for author in parse_authors(authors)]
    label = _intext_author_label(names, style)
    safe_year = str(year) if year else "n.d."
    if style == "mla":
        # MLA in-text is author + page; we have no reliable page, so author only.
        return f"({label})"
    if style == "chicago":
        return f"({label} {safe_year})"
    # APA and Harvard.
    return f"({label}, {safe_year})"


def _reference_author_label(names: list[_Name], style: str) -> str:
    """Build the author portion of a reference-list entry."""

    if not names:
        return "Anonymous"

    if style in {"apa", "harvard"}:
        formatted = [f"{n.surname}, {n.initials}".strip().rstrip(",") for n in names]
        if len(formatted) == 1:
            return formatted[0]
        joiner = " & " if style == "apa" else " and "
        return ", ".join(formatted[:-1]) + joiner + formatted[-1]

    if style in {"ama", "vancouver"}:
        return ", ".join(f"{n.surname} {n.initials_compact}".strip() for n in names)

    if style == "ieee":
        formatted = [f"{n.initials} {n.surname}".strip() for n in names]
        if len(formatted) == 1:
            return formatted[0]
        return ", ".join(formatted[:-1]) + " and " + formatted[-1]

    if style in {"mla", "chicago"}:
        # First author inverted ("Surname, Given"), the rest in natural order.
        first = f"{names[0].surname}, {names[0].full_given}".strip().rstrip(",")
        rest = [f"{n.full_given} {n.surname}".strip() for n in names[1:]]
        return ", ".join([first, *rest]) if rest else first

    return ", ".join(n.surname for n in names)


def reference(style: str, authors: object, year: object, title: object, index: int) -> str:
    """Return the full reference-list entry for one source."""

    style = normalize_style(style)
    names = [_split_name(author) for author in parse_authors(authors)]
    author_label = _reference_author_label(names, style)
    safe_year = str(year) if year else "n.d."
    safe_title = (str(title).strip() if title else "Untitled") or "Untitled"

    if style == "apa":
        return f"{author_label} ({safe_year}). {safe_title}."
    if style == "harvard":
        return f"{author_label} ({safe_year}) '{safe_title}'."
    if style == "mla":
        return f'{author_label}. "{safe_title}." {safe_year}.'
    if style == "chicago":
        return f'{author_label}. "{safe_title}." {safe_year}.'
    if style == "ieee":
        return f'[{index}] {author_label}, "{safe_title}," {safe_year}.'
    if style in {"ama", "vancouver"}:
        return f"{index}. {author_label}. {safe_title}. {safe_year}."
    return f"{author_label} ({safe_year}). {safe_title}."


def format_source(style: str, index: int, authors: object, year: object, title: object) -> dict[str, str]:
    """Convenience helper returning both representations for one source."""

    style = normalize_style(style)
    return {
        "style": style,
        "in_text": in_text(style, authors, year, index),
        "reference": reference(style, authors, year, title, index),
    }
