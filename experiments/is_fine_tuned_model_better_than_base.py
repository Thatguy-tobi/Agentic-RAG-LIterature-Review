"""One-command G-Tuned vs baseline answer-quality comparison (your Assessment phase).

This is the experiment your methodology's Assessment step calls for: measure the
G-Tuned generator "against a standard, non-fine-tuned RAG baseline" on RAGAS-style
Faithfulness and Answer Relevance/Correctness. It runs the SAME flashcard
questions through the SAME retrieval stack twice, changing only the generator
model, then prints a side-by-side table with the delta and saves a JSON report.

Only the generator differs between runs (retrieval, routing and the judge are
identical), so any difference is attributable to G-Tuning.

Requirements: GEMINI_API_KEY set (the judge), the retrieval stack available, the
flashcards dataset built, and BOTH models reachable. Easiest on the A6000 with
Ollama serving both the stock base and your fine-tuned model.

Usage (from the project root):
    python experiments/is_fine_tuned_model_better_than_base.py --gtuned gemma4-e4b-gtuned --baseline gemma4:e4b --limit 20 --k 5
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Allow running as `python experiments/is_fine_tuned_model_better_than_base.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.settings import get_settings
from src.agent.evaluation import Evaluator
from src.agent.pipeline import AgenticRagPipeline, LocalGemmaGenerator
from src.connections.reranker import CrossEncoderReranker
from src.logic.file_helpers import write_json
from src.connections.search_index import ChromaLiteratureStore


async def _eval_one(store, reranker, model_name: str, k: int, limit: int) -> dict:
    """Run answer-quality eval with the generator pinned to one model."""

    generator = LocalGemmaGenerator(model_override=model_name)
    pipeline = AgenticRagPipeline(store=store, reranker=reranker, generator=generator)
    evaluator = Evaluator(store=store, reranker=reranker, pipeline=pipeline)
    return await evaluator.evaluate_answers(k=k, limit=limit)


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Compare a G-Tuned generator against the stock baseline.")
    parser.add_argument("--gtuned", required=True, help="Your fine-tuned model name (e.g. Ollama tag gemma4-e4b-gtuned)")
    parser.add_argument("--baseline", default="gemma4:e4b", help="Stock baseline model name")
    parser.add_argument("--k", type=int, default=5, help="top-k passages per answer")
    parser.add_argument("--limit", type=int, default=20, help="number of flashcards to judge")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    settings = get_settings()
    store = ChromaLiteratureStore()
    reranker = CrossEncoderReranker()

    # Shared encoders are reused across both runs (only the generator changes).
    print(f"[1/2] Baseline : {args.baseline}")
    baseline = await _eval_one(store, reranker, args.baseline, args.k, args.limit)
    print(f"[2/2] G-Tuned  : {args.gtuned}")
    gtuned = await _eval_one(store, reranker, args.gtuned, args.k, args.limit)

    def fmt(value):
        return "n/a" if value is None else f"{value:.3f}"

    def delta(new, old):
        return "n/a" if (new is None or old is None) else f"{(new - old):+.3f}"

    print("\n=== G-Tuning vs Baseline (answer quality) ===")
    print(f"{'metric':<14}{'baseline':>12}{'g-tuned':>12}{'delta':>12}")
    for key in ("faithfulness", "correctness"):
        print(f"{key:<14}{fmt(baseline.get(key)):>12}{fmt(gtuned.get(key)):>12}{delta(gtuned.get(key), baseline.get(key)):>12}")
    print(f"\n(judged {gtuned.get('num_judged')} questions per model, k={args.k})")

    report = {
        "k": args.k,
        "limit": args.limit,
        "baseline_model": args.baseline,
        "gtuned_model": args.gtuned,
        "baseline": baseline,
        "gtuned": gtuned,
    }
    out = settings.fine_tuning_comparison_path
    write_json(out, report)
    print(f"Saved {out}")


if __name__ == "__main__":
    asyncio.run(_main())
