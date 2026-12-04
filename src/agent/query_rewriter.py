"""Transform natural language research needs into optimized search terms."""

from __future__ import annotations

import argparse
import asyncio
import re
from dataclasses import dataclass

from src.connections.gemini import GeminiJsonClient


@dataclass
class QueryTransformer:
    """Gemini-backed query optimizer.

    Academic APIs search best with explicit concepts and boolean structure.
    Users, however, tend to ask messy questions. This adapter preserves the
    original question for answer generation while producing a stricter query
    for arXiv, Semantic Scholar, and vector retrieval.
    """

    gemini: GeminiJsonClient | None = None

    def __post_init__(self) -> None:
        self.gemini = self.gemini or GeminiJsonClient()

    @staticmethod
    def _fallback_core_concept(user_input: str) -> str:
        cleaned = re.sub(r"\s+", " ", user_input.strip())
        cleaned = re.sub(r"[?!.]+$", "", cleaned)
        cleaned = re.sub(
            r"^(what\s+is|what\s+are|explain|tell\s+me\s+about|papers?\s+on|research\s+about|find\s+papers?\s+on)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned.strip() or user_input.strip()

    async def transform(self, user_input: str) -> dict:
        fallback = {
            "boolean_query": user_input,
            "must_have_terms": [],
            "nice_to_have_terms": [],
            "excluded_terms": [],
            "research_intent": "general literature search",
        }
        prompt = f"""
Return only valid JSON for this schema:
{{
  "boolean_query": "optimized boolean query for CS literature APIs",
  "must_have_terms": ["term"],
  "nice_to_have_terms": ["term"],
  "excluded_terms": ["term"],
  "research_intent": "short explanation of the user's research intent"
}}

User input:
{user_input}
"""
        return await self.gemini.generate_json(prompt, fallback=fallback)

    async def transform_for_ingestion(self, user_input: str) -> dict:
        """Extract search concepts before calling arXiv/Semantic Scholar.

        This method is intentionally separate from `transform`. A RAG query can
        be expressive and boolean-like, but paper discovery APIs usually perform
        better when given a compact concept, exact title phrase candidates, and
        a small list of technical keywords. The local scraper still performs
        defensive normalization and ranking if Gemini is unavailable.
        """

        normalized = self._fallback_core_concept(user_input)
        fallback = {
            "core_concept": normalized,
            "arxiv_search_phrase": normalized,
            "semantic_scholar_search_phrase": normalized,
            "exact_title_phrases": [normalized],
            "technical_keywords": [],
            "excluded_terms": [],
            "reason": "Fallback used because Gemini was unavailable.",
        }
        prompt = f"""
You are preparing an academic paper search query for Computer Science literature.
Return only valid JSON with this exact schema:
{{
  "core_concept": "short canonical research concept, no question words",
  "arxiv_search_phrase": "plain phrase for arXiv title/abstract search, no boolean operators",
  "semantic_scholar_search_phrase": "plain phrase for Semantic Scholar, no boolean operators",
  "exact_title_phrases": ["likely exact paper title phrase or method acronym"],
  "technical_keywords": ["important technical keyword"],
  "excluded_terms": ["irrelevant meaning to avoid"],
  "reason": "one sentence explaining the extraction"
}}

Rules:
- Remove conversational wrappers such as "what is", "explain", "find papers on".
- Preserve method names and acronyms exactly when they appear.
- Prefer the most specific phrase over broad words like LLM, AI, model, or tuning.
- Do not invent papers, citations, authors, or years.

User input:
{user_input}
"""
        result = await self.gemini.generate_json(prompt, fallback=fallback)
        if not isinstance(result, dict):
            return fallback
        return {**fallback, **result}


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Transform a messy research query into boolean search terms.")
    parser.add_argument("query", help="Natural language research query")
    args = parser.parse_args()
    result = await QueryTransformer().transform(args.query)
    print(result)


if __name__ == "__main__":
    asyncio.run(_main())
