"""Step 2: send downloaded PDFs to GROBID and save their structured text as JSON.

Needs a GROBID server running (see README). Reads the papers folder and writes
the extracted-text folder, both set in src/settings.py.

Usage (from the project root):
    python build_knowledge/step2_extract_text.py              # every PDF
    python build_knowledge/step2_extract_text.py --pdf x.pdf  # one PDF
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.connections.grobid import GrobidExtractor


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Extract PDFs with a local GROBID server.")
    parser.add_argument("--pdf", type=Path, help="Optional single PDF path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    extractor = GrobidExtractor()
    if args.pdf:
        async with aiohttp.ClientSession() as session:
            print(await extractor.extract_one(session, args.pdf))
    else:
        print(await extractor.extract_all())


if __name__ == "__main__":
    asyncio.run(_main())
