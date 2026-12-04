"""Step 1: search arXiv and Semantic Scholar and download matching papers.

PDFs are saved to the papers folder set in src/settings.py, skipping any paper
the library already has.

Usage (from the project root):
    python build_knowledge/step1_find_and_download_papers.py "dense retrieval" --max-results 10
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.connections.paper_search import PaperScraper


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
