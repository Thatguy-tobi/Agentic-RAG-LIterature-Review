"""Step 3: make question/answer cards from the extracted papers (needs Gemini).

Each card records the paper it came from, so the cards double as a test set for
experiments/does_reranking_find_better_sources.py. Output: flashcards_path in
src/settings.py.

Usage (from the project root):
    python build_knowledge/step3_make_question_cards.py --limit-per-paper 12
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.settings import get_settings
from src.connections.gemini import GeminiJsonClient
from src.logic.file_helpers import read_json, sha256_text, write_json
from src.connections.search_index import ChromaLiteratureStore


@dataclass
class DatasetBuilder:
    """Create strict JSON flashcards for training or evaluation.

    The flashcards are generated from GROBID-cleaned chunks rather than raw PDF
    text because extraction artifacts can teach the model bad patterns. This
    phase also produces stable IDs, which helps deduplicate training examples.
    """

    gemini: GeminiJsonClient | None = None

    def __post_init__(self) -> None:
        self.settings = get_settings()
        self.gemini = self.gemini or GeminiJsonClient()

    async def flashcards_for_chunk(self, title: str, chunk: str) -> list[dict]:
        # Fallback cards are tagged with origin="fallback" so the evaluation
        # harness can exclude them: raw chunk text is not a real QA pair and
        # silently poisons the metrics when Gemini was unavailable mid-build.
        fallback = [
            {
                "question": f"What is the main idea discussed in {title}?",
                "answer": chunk[:700],
                "evidence": chunk[:350],
                "difficulty": "medium",
                "origin": "fallback",
            }
        ]
        prompt = f"""
Return only valid JSON as an array of 2 to 4 flashcards.
Each item must have: question, answer, evidence, difficulty.
Use the supplied passage only.

Paper title: {title}
Passage:
{chunk}
"""
        result = await self.gemini.generate_json(prompt, fallback=fallback)
        return result if isinstance(result, list) else fallback

    async def build(self, limit_per_paper: int = 12) -> Path:
        records: list[dict] = []
        for path in sorted(self.settings.processed_text_path.glob("*.json")):
            paper = read_json(path, default={})
            title = paper.get("title", path.stem)
            chunks = ChromaLiteratureStore.chunk_paragraphs(paper.get("paragraphs") or [])
            for chunk in chunks[:limit_per_paper]:
                for card in await self.flashcards_for_chunk(title, chunk):
                    card["id"] = sha256_text(f"{title}:{card.get('question')}")[:24]
                    card["paper_title"] = title
                    card["paper_id"] = paper.get("paper_id")
                    records.append(card)
        output = self.settings.flashcards_path
        write_json(output, {"records": records, "count": len(records)})
        return output


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Build Gemini-generated flashcard dataset JSON.")
    parser.add_argument("--limit-per-paper", type=int, default=12)
    args = parser.parse_args()
    print(await DatasetBuilder().build(limit_per_paper=args.limit_per_paper))


if __name__ == "__main__":
    asyncio.run(_main())
