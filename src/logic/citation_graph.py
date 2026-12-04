"""Citation-graph builder.

Turns the extracted papers and their bibliographies into a node/edge graph for
visualisation:

- Every library paper is a node.
- If paper A's reference list contains paper B (also in the library), we add a
  direct "cites" edge A -> B.
- References that are shared by two or more library papers become reference
  nodes, with "references" edges from each citing paper. Shared references are
  what make the graph interesting: they reveal common intellectual ground
  between papers even when the papers do not cite each other directly.
- With include_all=True, every reference becomes a node (denser, useful for a
  single-paper view).

The builder only reads the processed JSON files, so it is fast and needs no
models.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.settings import get_settings
from src.logic.file_helpers import read_json, sha256_text


def _normalize_title(title: str) -> str:
    """Collapse a title to a comparison key (lowercase alphanumerics)."""

    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def build_citation_graph(processed_dir: Path | None = None, include_all: bool = False) -> dict[str, Any]:
    settings = get_settings()
    processed_dir = processed_dir or settings.processed_text_path

    documents = [read_json(path, default={}) for path in sorted(processed_dir.glob("*.json"))]

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    title_to_paper: dict[str, str] = {}

    def paper_id_of(document: dict[str, Any]) -> str:
        return document.get("paper_id") or sha256_text(document.get("title", ""))[:24]

    # Library paper nodes.
    for document in documents:
        pid = paper_id_of(document)
        title = document.get("title", "Untitled")
        nodes[pid] = {
            "id": pid,
            "label": title,
            "type": "paper",
            "year": str(document.get("year") or ""),
            "references": len(document.get("references") or []),
        }
        key = _normalize_title(title)
        if key:
            title_to_paper[key] = pid

    # References: direct citations between library papers, plus shared references.
    ref_groups: dict[str, dict[str, Any]] = {}
    for document in documents:
        pid = paper_id_of(document)
        for reference in document.get("references") or []:
            ref_title = reference.get("title") or ""
            key = _normalize_title(ref_title)
            if not key:
                continue
            target_paper = title_to_paper.get(key)
            if target_paper and target_paper != pid:
                edges.append({"source": pid, "target": target_paper, "type": "cites"})
                continue
            group = ref_groups.setdefault(key, {"title": ref_title, "papers": set(), "year": reference.get("year", "")})
            group["papers"].add(pid)

    for key, group in ref_groups.items():
        if not (include_all or len(group["papers"]) >= 2):
            continue
        rid = "ref:" + key[:48]
        nodes[rid] = {
            "id": rid,
            "label": group["title"],
            "type": "reference",
            "year": str(group.get("year") or ""),
            "shared_by": len(group["papers"]),
        }
        for pid in group["papers"]:
            edges.append({"source": pid, "target": rid, "type": "references"})

    paper_count = sum(1 for node in nodes.values() if node["type"] == "paper")
    return {
        "nodes": list(nodes.values()),
        "edges": edges,
        "include_all": include_all,
        "paper_count": paper_count,
        "reference_node_count": len(nodes) - paper_count,
    }
