"""Question: does the cross-encoder re-ranker find better sources than search alone?

Uses the question cards from build_knowledge/step3 as a test set. For each card
it checks whether a chunk from the card's own paper comes back in the top k,
first with DRAGON+ search alone, then with the re-ranker added, and reports
Hit@k, MRR and the difference. With --judge, Gemini also grades the answers.
The report is written to the results folder set in src/settings.py.

Usage (from the project root, with the search stack available):
    python experiments/does_reranking_find_better_sources.py --k 5 --limit 50
    python experiments/does_reranking_find_better_sources.py --k 5 --limit 20 --judge
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.evaluation import Evaluator


def _print_summary(report: dict[str, Any]) -> None:
    retrieval = report.get("retrieval", {})
    print(f"\nFlashcards evaluated: {retrieval.get('num_flashcards', 0)} (k={retrieval.get('k')})")
    bi = retrieval.get("bi_encoder")
    if bi:
        print(f"  Bi-encoder only : Hit@k={bi['hit_at_k']:.3f}  MRR={bi['mrr']:.3f}  (n={bi['n']})")
    two = retrieval.get("two_stage")
    if two:
        print(f"  + Cross-encoder : Hit@k={two['hit_at_k']:.3f}  MRR={two['mrr']:.3f}  (n={two['n']})")
        lift = retrieval.get("reranker_lift", {})
        print(f"  Reranker lift   : Hit@k {lift.get('hit_at_k', 0):+.3f}  MRR {lift.get('mrr', 0):+.3f}")
    answers = report.get("answers")
    if answers:
        faith = answers.get("faithfulness")
        corr = answers.get("correctness")
        faith_s = f"{faith:.3f}" if faith is not None else "n/a"
        corr_s = f"{corr:.3f}" if corr is not None else "n/a"
        print(f"  Answer quality  : faithfulness={faith_s}  correctness={corr_s}  (n={answers.get('num_judged')})")


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answer quality against flashcards.")
    parser.add_argument("--k", type=int, default=5, help="top-k used for retrieval metrics")
    parser.add_argument("--limit", type=int, default=None, help="evaluate at most this many flashcards")
    parser.add_argument("--judge", action="store_true", help="also grade answer faithfulness/correctness with Gemini")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    evaluator = Evaluator()
    flashcards = evaluator.load_flashcards()
    if not flashcards:
        print("No flashcards found. Build the dataset first: python build_knowledge/step3_make_question_cards.py")
        return

    report = await evaluator.run(k=args.k, limit=args.limit, judge=args.judge)
    path = evaluator.save_report(report)
    _print_summary(report)
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    asyncio.run(_main())
