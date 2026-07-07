"""Phase 1: extract structured text from PDFs with GROBID."""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path
from typing import Callable
from xml.etree import ElementTree as ET

import aiohttp

from core import telemetry
from core.config import get_settings
from core.sections import classify_section
from core.text_cleaning import clean_text
from core.utils import read_json, sha256_file, sha256_text, slugify, write_json


logger = logging.getLogger(__name__)
ProgressCallback = Callable[[str, int, int], None]
TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}


class GrobidExtractor:
    """Convert PDFs into title, abstract, author, year, and paragraph JSON.

    GROBID is kept outside the Python process because it is a JVM service with
    its own models and memory needs. Treating it as a local HTTP microservice is
    closer to the final deployment style and makes extraction independently
    restartable during long ingestion runs.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.manifest = read_json(self.settings.raw_pdf_path / "manifest.json", default={"papers": {}})

    @staticmethod
    def _text(element: ET.Element | None) -> str:
        if element is None:
            return ""
        # Every piece of extracted text is sanitized here, once, so the JSON,
        # the vector index, prompts, and training data all share one clean form.
        raw = " ".join(text.strip() for text in element.itertext() if text and text.strip())
        return clean_text(raw)

    @staticmethod
    def _parse_authors(root: ET.Element) -> list[str]:
        authors: list[str] = []
        for author in root.findall(".//tei:sourceDesc//tei:author", TEI_NS):
            forename = GrobidExtractor._text(author.find(".//tei:forename", TEI_NS))
            surname = GrobidExtractor._text(author.find(".//tei:surname", TEI_NS))
            name = " ".join(part for part in [forename, surname] if part).strip()
            if name:
                authors.append(name)
        return authors

    @staticmethod
    def _parse_year(root: ET.Element) -> str | None:
        date = root.find(".//tei:sourceDesc//tei:date", TEI_NS)
        when = date.attrib.get("when") if date is not None else None
        if when:
            return when[:4]
        return None

    def _parse_references(self, root: ET.Element) -> list[dict]:
        """Extract the bibliography entries GROBID parsed from the PDF.

        These power the citation graph: each reference's title lets us connect
        papers that cite the same work (or each other).
        """

        references: list[dict] = []
        for bibl in root.findall(".//tei:listBibl//tei:biblStruct", TEI_NS):
            title = self._text(bibl.find(".//tei:title", TEI_NS))
            if not title:
                continue
            authors = []
            for author in bibl.findall(".//tei:author", TEI_NS):
                forename = self._text(author.find(".//tei:forename", TEI_NS))
                surname = self._text(author.find(".//tei:surname", TEI_NS))
                name = " ".join(part for part in [forename, surname] if part).strip()
                if name:
                    authors.append(name)
            date = bibl.find(".//tei:date", TEI_NS)
            year = ""
            if date is not None:
                year = (date.attrib.get("when") or self._text(date))[:4]
            references.append({"title": title, "authors": authors, "year": year})
        return references

    def _parse_sections(self, root: ET.Element, abstract: str) -> list[dict]:
        """Group body paragraphs under their section headings.

        GROBID nests paragraphs inside <div> elements that usually carry a
        <head> (the section title). We keep that structure and attach a canonical
        section label so retrieval can be filtered by section later.
        """

        sections: list[dict] = []
        if abstract and len(abstract.split()) >= 10:
            sections.append({"heading": "Abstract", "section": "abstract", "paragraphs": [abstract]})

        body = root.find(".//tei:text/tei:body", TEI_NS)
        if body is None:
            return sections

        # Paragraphs sitting directly under <body> (not inside any <div>).
        loose = [self._text(paragraph) for paragraph in body.findall("tei:p", TEI_NS)]
        loose = [paragraph for paragraph in loose if len(paragraph.split()) >= 20]
        if loose:
            sections.append({"heading": "", "section": "other", "paragraphs": loose})

        for div in body.findall("tei:div", TEI_NS):
            heading = self._text(div.find("tei:head", TEI_NS))
            # Descendant <p> so nested subsections roll up under this section.
            paragraphs = [self._text(paragraph) for paragraph in div.findall(".//tei:p", TEI_NS)]
            paragraphs = [paragraph for paragraph in paragraphs if len(paragraph.split()) >= 20]
            if not paragraphs:
                continue
            sections.append(
                {"heading": heading, "section": classify_section(heading), "paragraphs": paragraphs}
            )
        return sections

    def parse_tei(self, tei_xml: str, pdf_path: Path) -> dict:
        root = ET.fromstring(tei_xml.encode("utf-8"))
        title = self._text(root.find(".//tei:titleStmt/tei:title", TEI_NS)) or pdf_path.stem
        abstract = self._text(root.find(".//tei:profileDesc/tei:abstract", TEI_NS))
        paragraphs = [self._text(paragraph) for paragraph in root.findall(".//tei:text//tei:body//tei:p", TEI_NS)]
        paragraphs = [paragraph for paragraph in paragraphs if len(paragraph.split()) >= 20]
        authors = self._parse_authors(root)
        year = self._parse_year(root)

        file_hash = sha256_file(pdf_path)
        # Recover the original source id (e.g. "arxiv:2507.16608v1") that the
        # scraper used as the manifest key. Carrying it through to the JSON, and
        # later into Chroma metadata, lets deduplication match on the same id the
        # scraper queries with instead of the GROBID content hash below.
        source_paper_id = ""
        manifest_match: dict = {}
        for candidate_id, paper in self.manifest.get("papers", {}).items():
            if paper.get("sha256") == file_hash:
                source_paper_id = candidate_id
                manifest_match = paper
                break
        if not authors:
            authors = manifest_match.get("authors") or []
        if not year:
            year = manifest_match.get("year")
        if not abstract:
            abstract = manifest_match.get("abstract") or ""

        # Built after the abstract fallback so the abstract section is complete.
        sections = self._parse_sections(root, abstract)
        references = self._parse_references(root)

        paper_id = sha256_text(f"{title}:{file_hash}")[:24]
        return {
            "paper_id": paper_id,
            "source_paper_id": source_paper_id,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "year": year,
            "paragraphs": paragraphs,
            "sections": sections,
            "references": references,
            "source_pdf": self.settings.path_for_storage(pdf_path),
            "source_sha256": file_hash,
        }

    async def extract_one(self, session: aiohttp.ClientSession, pdf_path: Path) -> Path | None:
        output_path = self.settings.processed_text_path / f"{slugify(pdf_path.stem)}.json"
        if output_path.exists():
            return output_path

        form = aiohttp.FormData()
        form.add_field("input", pdf_path.read_bytes(), filename=pdf_path.name, content_type="application/pdf")
        form.add_field("consolidateHeader", "1")
        url = f"{self.settings.grobid_url.rstrip('/')}/api/processFulltextDocument"
        started = time.perf_counter()
        try:
            async with session.post(url, data=form, timeout=aiohttp.ClientTimeout(total=180)) as response:
                response.raise_for_status()
                tei_xml = await response.text()
            parsed = self.parse_tei(tei_xml, pdf_path)
            write_json(output_path, parsed)
            telemetry.emit(
                "extract.paper",
                duration_ms=(time.perf_counter() - started) * 1000,
                pdf=pdf_path.name,
                sections=len(parsed.get("sections") or []),
                references=len(parsed.get("references") or []),
            )
            return output_path
        except Exception as exc:
            logger.warning("GROBID extraction failed for %s: %s", pdf_path.name, exc)
            telemetry.emit(
                "extract.paper", status="error",
                duration_ms=(time.perf_counter() - started) * 1000,
                pdf=pdf_path.name, error=str(exc)[:200],
            )
            return None

    async def extract_all(self, progress: ProgressCallback | None = None) -> list[Path]:
        pdfs = sorted(self.settings.raw_pdf_path.glob("*.pdf"))
        outputs: list[Path] = []
        async with aiohttp.ClientSession(headers={"User-Agent": "AgenticRAG-FYP/1.0"}) as session:
            for index, pdf_path in enumerate(pdfs, start=1):
                if progress:
                    progress(f"Extracting {pdf_path.name}", index, len(pdfs))
                output = await self.extract_one(session, pdf_path)
                if output:
                    outputs.append(output)
        return outputs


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
