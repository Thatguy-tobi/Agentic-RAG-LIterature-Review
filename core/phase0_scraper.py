"""Phase 0: asynchronous CS paper scraping with deduplication."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import aiohttp

from core import telemetry
from core.config import get_settings
from core.utils import read_json, sha256_file, slugify, write_json


logger = logging.getLogger(__name__)
ProgressCallback = Callable[[str, int, int], None]

# Semantic Scholar allows ~1 request/second cumulative across all endpoints, even
# with an API key. Serialise and space out our calls so we never exceed it.
_S2_LOCK = asyncio.Lock()
_S2_MIN_INTERVAL = 1.1  # seconds between Semantic Scholar requests
_s2_last_request = 0.0


async def _s2_throttle() -> None:
    """Block until at least _S2_MIN_INTERVAL has passed since the last S2 call."""

    global _s2_last_request
    async with _S2_LOCK:
        wait = _S2_MIN_INTERVAL - (time.monotonic() - _s2_last_request)
        if wait > 0:
            await asyncio.sleep(wait)
        _s2_last_request = time.monotonic()


@dataclass
class PaperCandidate:
    title: str
    pdf_url: str
    source: str
    paper_id: str
    authors: list[str]
    year: str | None = None
    abstract: str | None = None
    citations: int = 0


class PaperScraper:
    """Download papers from arXiv and Semantic Scholar.

    Network I/O is asynchronous because PDF downloads spend most of their time
    waiting on remote servers. Async lets the scraper keep several downloads in
    flight without spawning heavy threads, which is a clean defense point for a
    microservices project that may run on a modest cloud instance.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.manifest_path = self.settings.raw_pdf_path / "manifest.json"
        self.manifest = read_json(self.manifest_path, default={"papers": {}})

    @staticmethod
    def normalize_research_query(query: str) -> str:
        """Convert a user question into a compact academic search phrase.

        Literature APIs are not conversational search engines. If a user types
        "what is retrieval augmented dual instruction tuning", the useful
        search phrase is the research concept, not the classroom-style prefix
        "what is". This lightweight normalizer works even when Gemini is not
        configured, so ingestion quality does not depend on an external API key.
        """

        cleaned = query.strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = re.sub(r"[?!.]+$", "", cleaned)
        cleaned = re.sub(
            r"^(what\s+is|what\s+are|explain|tell\s+me\s+about|papers?\s+on|research\s+about|find\s+papers?\s+on)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned.strip() or query.strip()

    @staticmethod
    def _tokens(value: str) -> set[str]:
        stop_words = {
            "a",
            "an",
            "and",
            "are",
            "as",
            "for",
            "in",
            "is",
            "of",
            "on",
            "or",
            "the",
            "to",
            "what",
            "with",
        }
        return {token for token in re.findall(r"[a-z0-9]+", value.lower()) if len(token) > 2 and token not in stop_words}

    def _candidate_score(self, candidate: PaperCandidate, query: str) -> float:
        """Rank candidate papers before downloading expensive PDFs.

        The score strongly rewards exact phrase matches in the title, then token
        overlap in the title and abstract. This prevents one broad matched word
        from causing an unrelated but recent paper to be downloaded first.
        """

        phrase = query.lower()
        title = candidate.title.lower()
        abstract = (candidate.abstract or "").lower()
        query_tokens = self._tokens(query)
        title_tokens = self._tokens(candidate.title)
        abstract_tokens = self._tokens(candidate.abstract or "")
        if not query_tokens:
            return 0.0

        title_overlap = len(query_tokens & title_tokens) / len(query_tokens)
        abstract_overlap = len(query_tokens & abstract_tokens) / len(query_tokens)
        score = (title_overlap * 55.0) + (abstract_overlap * 25.0)
        if phrase and phrase in title:
            score += 120.0
        elif phrase and phrase in abstract:
            score += 35.0
        if query_tokens.issubset(title_tokens):
            score += 45.0
        # Influence signal (Semantic Scholar only): nudge well-cited papers up so
        # foundational / survey works surface for broad questions. Log-scaled and
        # capped so it never overrides topical relevance above.
        if candidate.citations:
            score += min(math.log1p(candidate.citations) * 6.0, 40.0)
        return score

    @staticmethod
    def _arxiv_query(search_phrase: str) -> str:
        """Build a relevance-oriented arXiv query for common CS categories."""

        safe_phrase = search_phrase.replace('"', " ")
        categories = " OR ".join(
            f"cat:{category}"
            for category in ("cs.AI", "cs.CL", "cs.LG", "cs.IR", "cs.DL", "cs.SE", "cs.CV")
        )
        return f'(ti:"{safe_phrase}" OR abs:"{safe_phrase}" OR all:"{safe_phrase}") AND ({categories})'

    def _known_ids(self) -> set[str]:
        return set(self.manifest.get("papers", {}).keys())

    def _existing_pdf_path(self, candidate: PaperCandidate) -> Path | None:
        """Return an existing local PDF path for a known paper."""

        if candidate.paper_id in self._known_ids():
            known_path = self.manifest.get("papers", {}).get(candidate.paper_id, {}).get("path")
            if known_path:
                resolved_path = self.settings.resolve_stored_path(known_path, base_dir=self.settings.raw_pdf_path)
                if resolved_path.exists():
                    return resolved_path
        expected = self.settings.raw_pdf_path / f"{slugify(candidate.paper_id)}.pdf"
        return expected if expected.exists() else None

    def _chroma_has_paper(self, candidate: PaperCandidate) -> bool:
        """Consult Chroma when available, but never let it block scraping."""

        try:
            from core.vector_store import ChromaLiteratureStore

            # candidate.paper_id is the scraper id (e.g. "arxiv:..."), which is
            # stored in Chroma as source_paper_id, not as the GROBID paper_id.
            return ChromaLiteratureStore().has_paper(source_paper_id=candidate.paper_id, title=candidate.title)
        except Exception as exc:
            logger.debug("Chroma dedupe unavailable during scrape: %s", exc)
            return False

    async def search_arxiv(self, query: str, max_results: int) -> list[PaperCandidate]:
        """Run the arXiv client in a thread because the package is synchronous."""

        def _search() -> list[PaperCandidate]:
            import arxiv

            client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=3)
            search = arxiv.Search(
                query=self._arxiv_query(query),
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            results = []
            for paper in client.results(search):
                arxiv_id = paper.entry_id.rsplit("/", 1)[-1]
                results.append(
                    PaperCandidate(
                        title=paper.title,
                        pdf_url=paper.pdf_url,
                        source="arxiv",
                        paper_id=f"arxiv:{arxiv_id}",
                        authors=[author.name for author in paper.authors],
                        year=str(paper.published.year) if paper.published else None,
                        abstract=paper.summary,
                    )
                )
            return results

        try:
            return await asyncio.to_thread(_search)
        except Exception as exc:
            logger.warning("arXiv search failed: %s", exc)
            return []

    async def search_semantic_scholar(self, query: str, max_results: int) -> list[PaperCandidate]:
        fields = "title,authors,year,abstract,openAccessPdf,paperId,citationCount"
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {"query": query, "limit": max_results, "fields": fields}
        # An API key lifts the rate limit far above the shared anonymous pool,
        # which returns 429 under any real load. Retry with backoff on 429.
        headers = {"x-api-key": self.settings.s2_api_key} if self.settings.s2_api_key else {}
        candidates: list[PaperCandidate] = []
        payload: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                await _s2_throttle()  # never exceed ~1 request/second
                async with aiohttp.ClientSession(headers=headers) as session:
                    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as response:
                        if response.status == 429:
                            await asyncio.sleep(2 * (attempt + 1))
                            continue
                        response.raise_for_status()
                        payload = await response.json()
                break
            except Exception as exc:
                logger.warning("Semantic Scholar search failed: %s", exc)
                return candidates
        if payload is None:
            logger.warning("Semantic Scholar still rate-limited after retries; using arXiv only.")
            return candidates

        for item in payload.get("data", []):
            pdf = item.get("openAccessPdf") or {}
            pdf_url = pdf.get("url")
            if not pdf_url:
                continue
            candidates.append(
                PaperCandidate(
                    title=item.get("title") or "Untitled",
                    pdf_url=pdf_url,
                    source="semantic_scholar",
                    paper_id=f"s2:{item.get('paperId')}",
                    authors=[author.get("name", "") for author in item.get("authors", []) if author.get("name")],
                    year=str(item.get("year")) if item.get("year") else None,
                    abstract=item.get("abstract"),
                    citations=int(item.get("citationCount") or 0),
                )
            )
        return candidates

    async def find_candidates(self, query: str, max_results: int) -> list[PaperCandidate]:
        search_phrase = self.normalize_research_query(query)
        fetch_count = max(max_results * 4, 20)
        arxiv_results, s2_results = await asyncio.gather(
            self.search_arxiv(search_phrase, max_results=fetch_count),
            self.search_semantic_scholar(search_phrase, max_results=fetch_count),
        )
        seen: set[str] = set()
        unique: list[PaperCandidate] = []
        for candidate in arxiv_results + s2_results:
            if candidate.paper_id in seen:
                continue
            seen.add(candidate.paper_id)
            unique.append(candidate)

        ranked = sorted(unique, key=lambda candidate: self._candidate_score(candidate, search_phrase), reverse=True)
        relevant = [candidate for candidate in ranked if self._candidate_score(candidate, search_phrase) > 0]
        return (relevant or ranked)[:max_results]

    async def _download_one(
        self,
        session: aiohttp.ClientSession,
        candidate: PaperCandidate,
        progress: ProgressCallback | None = None,
        index: int = 1,
        total: int = 1,
    ) -> dict[str, Any]:
        # Short title used in the live progress label shown in the chat dropdown.
        short_title = candidate.title[:70] + ("…" if len(candidate.title) > 70 else "")
        existing_path = self._existing_pdf_path(candidate)
        if existing_path:
            if progress:
                progress(f"Paper {index}/{total} already downloaded: {short_title}", total, total)
            return {
                "status": "existing",
                "paper_id": candidate.paper_id,
                "path": self.settings.path_for_storage(existing_path),
                "reason": "already downloaded",
            }
        if self._chroma_has_paper(candidate):
            if progress:
                progress(f"Paper {index}/{total} already indexed: {short_title}", total, total)
            return {"status": "skipped", "paper_id": candidate.paper_id, "reason": "already indexed"}

        filename = f"{slugify(candidate.paper_id)}.pdf"
        target = self.settings.raw_pdf_path / filename
        label = f"Downloading paper {index}/{total}: {short_title}"
        try:
            if progress:
                progress(label, 0, 1)
            async with session.get(candidate.pdf_url, timeout=aiohttp.ClientTimeout(total=120)) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if "pdf" not in content_type.lower() and not candidate.pdf_url.lower().endswith(".pdf"):
                    logger.info("Downloading non-PDF-labelled URL anyway: %s", candidate.pdf_url)
                # Stream the PDF so the dropdown can show a real byte-level percent
                # for the paper currently downloading, not just a paper counter.
                total_bytes = int(response.headers.get("Content-Length") or 0)
                downloaded = 0
                buffer = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    buffer.extend(chunk)
                    downloaded += len(chunk)
                    if progress and total_bytes:
                        progress(label, downloaded, total_bytes)
                data = bytes(buffer)
            target.write_bytes(data)
            if progress:
                progress(f"Saved paper {index}/{total}: {short_title}", total_bytes or 1, total_bytes or 1)
            file_hash = sha256_file(target)
            self.manifest.setdefault("papers", {})[candidate.paper_id] = {
                "title": candidate.title,
                "authors": candidate.authors,
                "year": candidate.year,
                "abstract": candidate.abstract,
                "source": candidate.source,
                "pdf_url": candidate.pdf_url,
                "path": self.settings.path_for_storage(target),
                "sha256": file_hash,
            }
            write_json(self.manifest_path, self.manifest)
            return {"status": "downloaded", "paper_id": candidate.paper_id, "path": self.settings.path_for_storage(target)}
        except Exception as exc:
            if target.exists():
                target.unlink(missing_ok=True)
            return {"status": "failed", "paper_id": candidate.paper_id, "error": str(exc)}

    async def download(self, query: str, max_results: int = 10, progress: ProgressCallback | None = None) -> list[dict[str, Any]]:
        self.settings.ensure_directories()
        candidates = await self.find_candidates(query, max_results=max_results)
        results: list[dict[str, Any]] = []
        async with aiohttp.ClientSession(headers={"User-Agent": "AgenticRAG-FYP/1.0"}) as session:
            for index, candidate in enumerate(candidates, start=1):
                result = await self._download_one(session, candidate, progress, index, len(candidates))
                telemetry.emit(
                    "ingest.paper",
                    status="error" if result.get("status") == "failed" else "ok",
                    paper_id=result.get("paper_id"),
                    outcome=result.get("status"),
                    title=candidate.title[:120],
                    source=candidate.source,
                )
                results.append(result)
        return results


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Download CS papers with deduplication.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--max-results", type=int, default=10)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    results = await PaperScraper().download(args.query, max_results=args.max_results)
    for result in results:
        print(result)


if __name__ == "__main__":
    asyncio.run(_main())
