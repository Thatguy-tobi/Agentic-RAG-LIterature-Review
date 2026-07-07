"""Phase 7: RAG evaluation harness.

The Phase 1.5 dataset builder turns each paper chunk into flashcards
(question / answer / evidence) that record which paper they came from. That
gives us a grounded QA set with known provenance, which we reuse here to measure
the system rather than just assert that it works.

Two things are measured:

1. Retrieval quality - when we query with a flashcard's question, do we retrieve
   a chunk from the paper that flashcard came from? Reported as Hit@k and MRR,
   and computed both for the bi-encoder alone and for the full two-stage
   (bi-encoder + cross-encoder) pipeline, so the re-ranker's contribution is
   measurable (an A/B you can put on a slide).
2. Answer quality (optional, needs Gemini) - generate an answer and have Gemini
   judge whether it is faithful to the retrieved context and correct against the
   reference answer.

Run it from the project root with the retrieval stack available:

    python -m core.evaluation --k 5 --limit 50          # retrieval metrics
    python -m core.evaluation --k 5 --limit 20 --judge   # also answer quality
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.config import get_settings
from core.reranker import CrossEncoderReranker
from core.utils import read_json, write_json
from core.vector_store import ChromaLiteratureStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievalMetrics:
    """Aggregate retrieval metrics over a set of flashcards."""

    n: int
    hit_at_k: float
    mrr: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Evaluator:
    """Measure retrieval (and optionally answer) quality against flashcards."""

    def __init__(
        self,
        store: ChromaLiteratureStore | None = None,
        reranker: CrossEncoderReranker | None = None,
        pipeline: Any | None = None,
    ) -> None:
        self.settings = get_settings()
        self.store = store or ChromaLiteratureStore()
        self.reranker = reranker or CrossEncoderReranker()
        self._pipeline = pipeline  # created lazily only if answer eval is requested

    # -- data ---------------------------------------------------------------

    def load_flashcards(self, path: Path | None = None) -> list[dict[str, Any]]:
        path = path or (self.settings.dataset_path / "flashcards.json")
        data = read_json(path, default={"records": []})
        records = data.get("records", []) if isinstance(data, dict) else []
        # Keep only usable rows: a question and a known source paper. Fallback
        # records (raw chunk text emitted when Gemini was unavailable during
        # dataset building) are excluded — they are not real QA pairs and would
        # silently inflate or deflate the metrics.
        return [
            r
            for r in records
            if r.get("question") and r.get("paper_id") and r.get("origin") != "fallback"
        ]

    # -- retrieval ----------------------------------------------------------

    def _retrieved_paper_ids(self, query: str, k: int, use_reranker: bool) -> list[str]:
        candidate_k = max(k, self.settings.rerank_candidates) if use_reranker else k
        matches = self.store.search(query, candidate_k)
        if use_reranker and self.reranker.enabled and matches:
            matches = self.reranker.rerank(query, matches, k)
        else:
            matches = matches[:k]
        return [str((m.get("metadata") or {}).get("paper_id") or "") for m in matches]

    def _retrieval_metrics(self, flashcards: list[dict[str, Any]], k: int, use_reranker: bool) -> RetrievalMetrics:
        hits = 0
        reciprocal_rank_sum = 0.0
        n = 0
        for card in flashcards:
            gold = str(card.get("paper_id") or "")
            question = card.get("question") or ""
            if not gold or not question:
                continue
            n += 1
            retrieved = self._retrieved_paper_ids(question, k, use_reranker)
            rank = next((i + 1 for i, pid in enumerate(retrieved) if pid == gold), None)
            if rank is not None:
                hits += 1
                reciprocal_rank_sum += 1.0 / rank
        return RetrievalMetrics(
            n=n,
            hit_at_k=(hits / n) if n else 0.0,
            mrr=(reciprocal_rank_sum / n) if n else 0.0,
        )

    def evaluate_retrieval(self, k: int = 5, limit: int | None = None) -> dict[str, Any]:
        flashcards = self.load_flashcards()
        if limit:
            flashcards = flashcards[:limit]
        report: dict[str, Any] = {"k": k, "num_flashcards": len(flashcards)}
        report["bi_encoder"] = self._retrieval_metrics(flashcards, k, use_reranker=False).as_dict()
        if self.reranker.enabled:
            two_stage = self._retrieval_metrics(flashcards, k, use_reranker=True).as_dict()
            report["two_stage"] = two_stage
            report["reranker_lift"] = {
                "hit_at_k": round(two_stage["hit_at_k"] - report["bi_encoder"]["hit_at_k"], 4),
                "mrr": round(two_stage["mrr"] - report["bi_encoder"]["mrr"], 4),
            }
        return report

    # -- answer quality (optional, Gemini judge) ----------------------------

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            from core.rag_pipeline import AgenticRagPipeline

            self._pipeline = AgenticRagPipeline(store=self.store, reranker=self.reranker)
        return self._pipeline

    async def _judge(self, question: str, generated: str, reference: str, context: str) -> dict[str, Any]:
        fallback = {"faithful": None, "correct": None, "reason": "judge unavailable"}
        prompt = f"""
You are grading a retrieval-augmented answer. Return only JSON:
{{"faithful": true, "correct": true, "reason": "short"}}
- faithful: is the generated answer supported by the retrieved context, without fabrication?
- correct: does it agree with the reference answer?

Question:
{question}

Reference answer:
{reference}

Retrieved context:
{context}

Generated answer:
{generated}
"""
        pipeline = self._get_pipeline()
        result = await pipeline.gemini.generate_json(prompt, fallback=fallback)
        return result if isinstance(result, dict) else fallback

    async def evaluate_answers(self, k: int = 5, limit: int | None = 20) -> dict[str, Any]:
        flashcards = self.load_flashcards()
        if limit:
            flashcards = flashcards[:limit]
        pipeline = self._get_pipeline()
        faithful = 0
        correct = 0
        judged = 0
        for card in flashcards:
            question = card.get("question") or ""
            reference = card.get("answer") or card.get("evidence") or ""
            # Force the plain retrieval route: evaluation measures retrieval +
            # generation quality, so the router must not divert questions to
            # "clarify" (skewing scores) or burn a Gemini planning call per card.
            eval_plan = {
                "route": "rag",
                "needs_download": False,
                "reason": "evaluation harness",
                "boolean_query": question,
                "research_intent": "evaluation",
                "clarifying_question": "",
                "section": "",
            }
            response = await pipeline.answer(question, top_k=k, plan=eval_plan)
            context = "\n\n".join(source.get("chunk", "") for source in response.get("sources", []))
            verdict = await self._judge(question, response.get("answer", ""), reference, context)
            if verdict.get("faithful") is not None or verdict.get("correct") is not None:
                judged += 1
                faithful += 1 if verdict.get("faithful") else 0
                correct += 1 if verdict.get("correct") else 0
        return {
            "k": k,
            "num_judged": judged,
            "faithfulness": (faithful / judged) if judged else None,
            "correctness": (correct / judged) if judged else None,
        }

    # -- orchestration ------------------------------------------------------

    async def run(self, k: int = 5, limit: int | None = None, judge: bool = False) -> dict[str, Any]:
        report: dict[str, Any] = {"retrieval": self.evaluate_retrieval(k=k, limit=limit)}
        if judge:
            report["answers"] = await self.evaluate_answers(k=k, limit=limit or 20)
        return report

    def save_report(self, report: dict[str, Any], path: Path | None = None) -> Path:
        path = path or (self.settings.dataset_path / "eval_report.json")
        write_json(path, report)
        return path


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
        print("No flashcards found. Build the dataset first: python core/phase1_5_dataset_builder.py")
        return

    report = await evaluator.run(k=args.k, limit=args.limit, judge=args.judge)
    path = evaluator.save_report(report)
    _print_summary(report)
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    asyncio.run(_main())
