"""Canonical paper sections and a heading classifier.

GROBID exposes a paper's structure as section headings (Introduction, Methods,
Results, ...). Those raw headings vary wildly ("3. Experimental Results",
"IV. METHOD"), so we map them onto a small set of canonical sections. The same
canonical labels are used when (a) tagging chunks at indexing time and (b)
letting the agent target a section at query time, so both ends agree.
"""

from __future__ import annotations

# Order matters: the first matching keyword group wins, so more specific or
# higher-priority sections are listed before broader ones.
_SECTION_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("abstract", ("abstract",)),
    ("conclusion", ("conclusion", "concluding", "future work")),
    ("results", ("result", "finding", "ablation")),
    ("discussion", ("discussion", "limitation")),
    ("experiment", ("experiment", "evaluation", "implementation", "dataset", "setup")),
    ("related_work", ("related work", "background", "prior work", "literature")),
    ("method", ("method", "approach", "architecture", "model", "framework", "proposed", "design")),
    ("introduction", ("introduction", "motivation", "overview")),
]

CANONICAL_SECTIONS: tuple[str, ...] = tuple(name for name, _ in _SECTION_KEYWORDS)


def classify_section(heading: str | None) -> str:
    """Map a raw GROBID heading onto a canonical section, or 'other'."""

    text = (heading or "").lower()
    if not text.strip():
        return "other"
    for canonical, keywords in _SECTION_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return canonical
    return "other"


def normalize_section(value: str | None) -> str:
    """Return a valid canonical section, or '' if the value is not one."""

    if not value:
        return ""
    key = str(value).strip().lower()
    return key if key in set(CANONICAL_SECTIONS) else ""
