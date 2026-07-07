"""Small utility helpers shared across ingestion and retrieval."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: Path) -> str:
    """Hash a file in chunks to avoid loading large PDFs into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def slugify(value: str, fallback: str = "paper") -> str:
    """Create a filesystem-safe identifier from titles, DOIs, or arXiv IDs."""

    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip().lower()).strip("-")
    return cleaned[:140] or fallback


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True)


def batched(items: list[Any], size: int) -> Iterable[list[Any]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]


def apa_author_label(authors: list[str] | None) -> str:
    """Return the author portion used in compact APA in-text citations."""

    if not authors:
        return "Unknown"
    surnames = [author.split(",")[0].strip() if "," in author else author.split()[-1] for author in authors]
    if len(surnames) == 1:
        return surnames[0]
    if len(surnames) == 2:
        return f"{surnames[0]} & {surnames[1]}"
    return f"{surnames[0]} et al."


def apa_in_text(authors: list[str] | None, year: str | int | None) -> str:
    """Format the compact citation style requested by the project."""

    safe_year = str(year) if year else "n.d."
    return f"({apa_author_label(authors)}, {safe_year})"
