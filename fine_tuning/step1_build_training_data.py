"""Rebuild the G-Tuning dataset as grounded (Query, Context, Answer) triplets.

Why this exists
---------------
The v1 dataset (query, answer, source_document-filename) trained the generator
to answer research questions from parametric memory - no context in the prompt,
no citations in the targets - which produced a model that confidently ignores
retrieved evidence. This script converts that same raw QA material into what
the methodology actually calls for:

- INPUT  = the exact generation prompt the app serves at inference
           (src.agent.prompts.build_generation_prompt: instructions + fenced,
           marker-labelled context chunks + question),
- TARGET = the answer with the supporting source's inline citation marker,
- plus "insufficient context" negatives that teach the model to refuse instead
  of inventing, and a held-out validation split by PAPER (row-level splits leak
  because ~67 QAs share each paper).

Records whose answer cannot be matched to any chunk of its source paper are
dropped (they cannot be grounded, and many are themselves generation noise).

Usage (from the project root; processed dir = folder of extracted paper JSONs):

    python fine_tuning/step1_build_training_data.py \
        --qa "C:/Users/Work/Downloads/CLEANED_FINAL_g_tuning_dataset.jsonl" \
        --processed-dir local_data/extracted_text \
        --out-dir local_data/training_data/gtuning_v2

Output: train.jsonl / val.jsonl where each line is
    {"messages": [{"role": "user", "content": <prompt>},
                  {"role": "assistant", "content": <target>}],
     "kind": "grounded" | "insufficient", "source_document": ...}
which any HF/Unsloth notebook consumes via tokenizer.apply_chat_template.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.logic.citations import format_source
from src.agent.prompts import build_generation_prompt
from src.logic.text_cleaning import clean_text
from src.connections.search_index import ChromaLiteratureStore
from src.settings import get_settings

_ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}")
_STOPWORDS = {
    "the", "and", "for", "are", "that", "this", "with", "from", "which", "what",
    "how", "why", "does", "can", "into", "when", "their", "there", "these",
    "those", "than", "then", "them", "were", "have", "has", "been", "its",
    "such", "also", "used", "using", "based", "more", "most", "over", "under",
}
_MARKER_RE = re.compile(r"\(\w[\w\s.&-]* et al\.,? \d{4}\)|\(\w[\w-]+,? \d{4}\)|\[\d+\]")

_REFUSALS = [
    "The retrieved context does not contain the information needed to answer this "
    "question; none of the provided sources address it.",
    "I can't answer this from the retrieved context - the provided sources do not "
    "cover this topic, so answering would require information they don't contain.",
]


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 3 and token not in _STOPWORDS
    }


def _paragraphs_of(document: dict) -> list[str]:
    """Extract paragraph text from an extracted-paper JSON, schema-tolerantly."""

    paragraphs: list[str] = []
    for section in document.get("sections") or []:
        paragraphs.extend(section.get("paragraphs") or [])
    if not paragraphs:
        paragraphs = list(document.get("paragraphs") or [])
    if not paragraphs:
        # Colab extraction schema: {"title": ..., "body_text": [paragraph, ...]}
        body = document.get("body_text")
        if isinstance(body, list):
            paragraphs = [p for p in body if isinstance(p, str)]
    if not paragraphs and isinstance(document.get("text"), str):
        paragraphs = [p for p in document["text"].split("\n\n") if p.strip()]
    abstract = document.get("abstract")
    if abstract and abstract not in paragraphs:
        paragraphs.insert(0, abstract)
    return [clean_text(p) for p in paragraphs if p and len(str(p).split()) >= 15]


def load_papers(processed_dir: Path) -> dict[str, dict]:
    """Load every paper JSON into {filename: {title, authors, year, chunks}}."""

    papers: dict[str, dict] = {}
    for path in sorted(processed_dir.glob("*.json")):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        paragraphs = _paragraphs_of(document)
        if not paragraphs:
            continue
        chunks = ChromaLiteratureStore.chunk_paragraphs(paragraphs, max_words=180, overlap_words=30)
        title = document.get("title") or path.stem.replace("_", " ")
        authors = document.get("authors") or []
        year = str(document.get("year") or "")
        if not authors:
            # No author metadata (Colab schema): use the first distinctive title
            # word so every paper still gets a distinguishable in-text marker
            # (e.g. "(UniPrefill, 2026)") instead of them all collapsing to
            # "(Anonymous, n.d.)", which would ruin citation supervision.
            lead = next((w.strip(":,.") for w in title.split() if len(w.strip(":,.")) > 2), "Unknown")
            authors = [lead]
        if not year:
            arxiv = _ARXIV_ID.search(path.name)
            if arxiv:
                year = f"20{arxiv.group()[:2]}"
        papers[path.name] = {
            "title": title,
            "authors": authors,
            "year": year,
            "chunks": chunks,
        }
    return papers


def resolve_paper(source_document: str, papers: dict[str, dict]) -> str | None:
    """Match a QA row's source_document to a loaded paper file.

    Tries the exact filename, then the arXiv id embedded in both names, then a
    loose title-token overlap - the QA set and the processed folder were often
    produced on different machines with different naming schemes.
    """

    if source_document in papers:
        return source_document
    wanted_id = _ARXIV_ID.search(source_document or "")
    if wanted_id:
        for name in papers:
            found = _ARXIV_ID.search(name)
            if found and found.group() == wanted_id.group():
                return name
    wanted_tokens = _content_tokens(re.sub(r"\.json$", "", source_document or "").replace("_", " "))
    if wanted_tokens:
        best_name, best_score = None, 0.0
        for name, paper in papers.items():
            have = _content_tokens(name.replace("_", " ") + " " + paper["title"])
            score = len(wanted_tokens & have) / len(wanted_tokens)
            if score > best_score:
                best_name, best_score = name, score
        if best_score >= 0.5:
            return best_name
    return None


def best_chunk(answer: str, query: str, chunks: list[str]) -> tuple[int, float]:
    """Return (index, score) of the chunk that best supports answer+query."""

    answer_tokens = _content_tokens(answer)
    query_tokens = _content_tokens(query)
    best_index, best_score = -1, 0.0
    for index, chunk in enumerate(chunks):
        chunk_tokens = _content_tokens(chunk)
        if not answer_tokens:
            continue
        score = len(answer_tokens & chunk_tokens) / len(answer_tokens)
        score += 0.15 * (len(query_tokens & chunk_tokens) / len(query_tokens) if query_tokens else 0)
        if score > best_score:
            best_index, best_score = index, score
    return best_index, best_score


def build(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    papers = load_papers(Path(args.processed_dir))
    if not papers:
        raise SystemExit(f"No usable paper JSONs found in {args.processed_dir}")
    print(f"Loaded {len(papers)} papers with chunks.")

    rows = []
    with open(args.qa, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    stats = Counter()
    per_paper: dict[str, int] = defaultdict(int)
    seen_pairs: set[tuple[str, str]] = set()
    examples: list[dict] = []
    paper_names = list(papers)

    for row in rows:
        query = row.get("query")
        answer = row.get("answer")
        if not isinstance(query, str) or not isinstance(answer, str) or not query.strip() or not answer.strip():
            stats["dropped_corrupt"] += 1
            continue
        query, answer = clean_text(query), clean_text(answer)
        pair_key = (query.lower(), answer.lower())
        if pair_key in seen_pairs:
            stats["dropped_duplicate"] += 1
            continue
        seen_pairs.add(pair_key)

        paper_name = resolve_paper(str(row.get("source_document") or ""), papers)
        if paper_name is None:
            stats["dropped_no_paper"] += 1
            continue
        if per_paper[paper_name] >= args.per_paper_cap:
            stats["dropped_paper_cap"] += 1
            continue

        paper = papers[paper_name]
        support_index, score = best_chunk(answer, query, paper["chunks"])
        if support_index < 0 or score < args.min_overlap:
            stats["dropped_ungrounded"] += 1
            continue

        # Assemble the context pool: the supporting chunk + distractors from
        # other papers, shuffled so position carries no signal.
        distractor_names = rng.sample([n for n in paper_names if n != paper_name], k=min(args.distractors, len(paper_names) - 1))
        contexts = [{"paper": paper_name, "text": paper["chunks"][support_index], "supporting": True}]
        for name in distractor_names:
            contexts.append({"paper": name, "text": rng.choice(papers[name]["chunks"]), "supporting": False})
        rng.shuffle(contexts)

        prompt_contexts, support_marker = [], ""
        for position, ctx in enumerate(contexts, start=1):
            meta = papers[ctx["paper"]]
            marker = format_source("apa", position, meta["authors"], meta["year"], meta["title"])["in_text"]
            prompt_contexts.append({"text": ctx["text"], "in_text": marker})
            if ctx["supporting"]:
                support_marker = marker

        # Citation supervision: the target always carries its source's marker.
        target = answer if _MARKER_RE.search(answer) else f"{answer.rstrip('.')} {support_marker}."

        examples.append({
            "messages": [
                {"role": "user", "content": build_generation_prompt(query, prompt_contexts, "apa")},
                {"role": "assistant", "content": target},
            ],
            "kind": "grounded",
            "source_document": paper_name,
        })
        per_paper[paper_name] += 1
        stats["grounded"] += 1

        # Refusal negatives: same question, context deliberately unrelated ->
        # the model learns that memory is off-limits when evidence is absent.
        if stats["grounded"] % int(1 / args.negative_rate) == 0:
            neg_names = rng.sample([n for n in paper_names if n != paper_name], k=min(args.distractors + 1, len(paper_names) - 1))
            neg_contexts = []
            for position, name in enumerate(neg_names, start=1):
                meta = papers[name]
                marker = format_source("apa", position, meta["authors"], meta["year"], meta["title"])["in_text"]
                neg_contexts.append({"text": rng.choice(papers[name]["chunks"]), "in_text": marker})
            examples.append({
                "messages": [
                    {"role": "user", "content": build_generation_prompt(query, neg_contexts, "apa")},
                    {"role": "assistant", "content": rng.choice(_REFUSALS)},
                ],
                "kind": "insufficient",
                "source_document": paper_name,
            })
            stats["insufficient"] += 1

    # Split by paper so validation measures generalisation, not memorisation.
    unique_papers = sorted({example["source_document"] for example in examples})
    rng.shuffle(unique_papers)
    val_count = max(1, int(len(unique_papers) * args.val_fraction))
    val_papers = set(unique_papers[:val_count])
    train = [e for e in examples if e["source_document"] not in val_papers]
    val = [e for e in examples if e["source_document"] in val_papers]
    rng.shuffle(train)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train.jsonl", train), ("val.jsonl", val)):
        with open(out_dir / name, "w", encoding="utf-8") as handle:
            for example in subset:
                handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    print("\n=== build report ===")
    for key in ("grounded", "insufficient", "dropped_ungrounded", "dropped_no_paper",
                "dropped_paper_cap", "dropped_duplicate", "dropped_corrupt"):
        print(f"{key:>20}: {stats[key]}")
    print(f"{'train examples':>20}: {len(train)}")
    print(f"{'val examples':>20}: {len(val)}  (from {val_count} held-out papers)")
    print(f"\nWrote {out_dir / 'train.jsonl'} and {out_dir / 'val.jsonl'}")
    print("Recommended training: 1-2 epochs, early-stop on val loss.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build grounded G-Tuning triplets from the v1 QA JSONL.")
    parser.add_argument("--qa", required=True, help="Path to the v1 (query/answer/source_document) JSONL")
    parser.add_argument("--processed-dir", required=True, help="Folder of extracted paper JSONs")
    parser.add_argument("--out-dir", default=None, help="Output folder (default: fine_tuning_data_path in src/settings.py)")
    parser.add_argument("--per-paper-cap", type=int, default=30)
    parser.add_argument("--distractors", type=int, default=3)
    parser.add_argument("--negative-rate", type=float, default=0.12, help="Refusal examples per grounded example")
    parser.add_argument("--min-overlap", type=float, default=0.25, help="Minimum answer-token recall in the supporting chunk")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Fraction of PAPERS held out for validation")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = str(get_settings().fine_tuning_data_path)
    build(args)


if __name__ == "__main__":
    main()
