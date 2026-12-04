"""DRAGON+ embeddings and ChromaDB storage for academic paper chunks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.settings import get_settings
from src.logic.file_helpers import batched, read_json, sha256_text


logger = logging.getLogger(__name__)


@dataclass
class DragonPlusEmbedder:
    """Asymmetric DRAGON+ embedding adapter.

    DRAGON+ uses separate encoders for queries and passages. That matters for a
    RAG defense because research questions and paper paragraphs have different
    linguistic shapes; asymmetric encoders are trained to bring those two shapes
    into the same vector space without pretending they are identical texts.
    """

    context_model_name: str | None = None
    query_model_name: str | None = None
    device: str | None = None

    def __post_init__(self) -> None:
        settings = get_settings()
        self.context_model_name = self.context_model_name or settings.dragon_context_model
        self.query_model_name = self.query_model_name or settings.dragon_query_model
        self.device = self.device or settings.embedding_device
        self._context_tokenizer: Any | None = None
        self._context_model: Any | None = None
        self._query_tokenizer: Any | None = None
        self._query_model: Any | None = None

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device or "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_pair(self, is_query: bool) -> tuple[Any, Any]:
        from transformers import AutoModel, AutoTokenizer

        model_name = self.query_model_name if is_query else self.context_model_name
        if is_query and self._query_model is None:
            self._query_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._query_model = AutoModel.from_pretrained(model_name).to(self._resolve_device())
            self._query_model.eval()
        if not is_query and self._context_model is None:
            self._context_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._context_model = AutoModel.from_pretrained(model_name).to(self._resolve_device())
            self._context_model.eval()
        return (
            (self._query_tokenizer, self._query_model)
            if is_query
            else (self._context_tokenizer, self._context_model)
        )

    def encode(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        import torch

        tokenizer, model = self._load_pair(is_query=is_query)
        vectors: list[list[float]] = []
        for batch in batched(texts, 16):
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.no_grad():
                output = model(**encoded)
                pooled = output.last_hidden_state[:, 0, :]
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.extend(pooled.detach().cpu().tolist())
        return vectors


class ChromaLiteratureStore:
    """Persistent ChromaDB collection for chunks and metadata."""

    def __init__(self, embedder: DragonPlusEmbedder | None = None) -> None:
        self.settings = get_settings()
        self.embedder = embedder or DragonPlusEmbedder()
        self._client: Any | None = None
        self._collection: Any | None = None
        # Small query-embedding cache: repeated questions (demos, the agent
        # re-searching a refined-then-reverted query, evaluations) skip a full
        # encoder forward pass.
        self._query_cache: dict[str, list[float]] = {}

    def _load_collection(self) -> Any:
        if self._collection is None:
            import chromadb

            self.settings.chroma_path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.settings.chroma_path))
            self._collection = self._client.get_or_create_collection(
                name=self.settings.chroma_collection,
                metadata={
                    "hnsw:space": "cosine",
                    # Recorded so a future embedding-model swap is detectable:
                    # querying an index built with a different encoder silently
                    # returns garbage similarities otherwise.
                    "embedding_model": self.settings.dragon_context_model,
                },
            )
            indexed_with = (self._collection.metadata or {}).get("embedding_model")
            if indexed_with and indexed_with != self.settings.dragon_context_model:
                logger.warning(
                    "Embedding model mismatch: collection %r was indexed with %r but the "
                    "configured encoder is %r. Re-index before trusting retrieval results.",
                    self.settings.chroma_collection,
                    indexed_with,
                    self.settings.dragon_context_model,
                )
        return self._collection

    def has_paper(
        self,
        paper_id: str | None = None,
        sha256: str | None = None,
        title: str | None = None,
        source_paper_id: str | None = None,
    ) -> bool:
        """Check whether a paper exists before download or embedding.

        `source_paper_id` is the scraper's id (e.g. "arxiv:..."); `paper_id` is
        the GROBID content hash used as the Chroma id. The scraper only knows the
        former at discovery time, so deduplication must be able to match on it.
        """

        try:
            collection = self._load_collection()
            filters: list[dict[str, Any]] = []
            if paper_id:
                filters.append({"paper_id": paper_id})
            if source_paper_id:
                filters.append({"source_paper_id": source_paper_id})
            if sha256:
                filters.append({"source_sha256": sha256})
            if title:
                filters.append({"title": title})
            for where in filters:
                result = collection.get(where=where, limit=1)
                if result.get("ids"):
                    return True
        except Exception as exc:
            logger.debug("Chroma deduplication check skipped: %s", exc)
        return False

    @staticmethod
    def chunk_paragraphs(paragraphs: list[str], max_words: int = 220, overlap_words: int = 40) -> list[str]:
        """Create semantically useful chunks while preserving paragraph order.

        Accumulates word-by-word so a single paragraph longer than ``max_words``
        is split too. (Previously an oversized paragraph became one giant chunk;
        the embedder truncates at 512 tokens, so the tail of such chunks was
        invisible to retrieval while still being pasted into prompts.)
        """

        chunks: list[str] = []
        current: list[str] = []
        for paragraph in paragraphs:
            words = paragraph.split()
            if not words:
                continue
            for word in words:
                current.append(word)
                if len(current) >= max_words:
                    chunks.append(" ".join(current))
                    current = current[-overlap_words:] if overlap_words else []
        if current and (not chunks or len(current) > overlap_words):
            chunks.append(" ".join(current))
        return chunks

    @staticmethod
    def section_chunks(document: dict[str, Any]) -> list[tuple[str, str, str]]:
        """Return (chunk_text, section, heading) tuples for a paper.

        Uses the structured `sections` (new extractor output) when present so each
        chunk keeps its section label; falls back to the flat `paragraphs` list
        (older JSON) tagged as the generic "body" section.
        """

        records: list[tuple[str, str, str]] = []
        sections = document.get("sections")
        if sections:
            for section in sections:
                label = section.get("section") or "other"
                heading = section.get("heading") or ""
                for chunk in ChromaLiteratureStore.chunk_paragraphs(section.get("paragraphs") or []):
                    records.append((chunk, label, heading))
        else:
            for chunk in ChromaLiteratureStore.chunk_paragraphs(document.get("paragraphs") or []):
                records.append((chunk, "body", ""))
        return records

    def index_processed_file(self, path: Path) -> int:
        """Embed one extracted JSON paper into ChromaDB."""

        document = read_json(path, default={})
        records = self.section_chunks(document)
        if not records:
            return 0
        chunks = [text for text, _, _ in records]

        paper_id = document.get("paper_id") or sha256_text(document.get("title", path.stem))
        source_paper_id = document.get("source_paper_id", "")
        source_sha256 = document.get("source_sha256", "")
        if self.has_paper(paper_id=paper_id, source_paper_id=source_paper_id or None, sha256=source_sha256):
            return 0

        embeddings = self.embedder.encode(chunks, is_query=False)
        collection = self._load_collection()
        ids = [f"{paper_id}:{index}" for index in range(len(chunks))]
        metadatas = []
        for index, (chunk, section_label, heading) in enumerate(records):
            metadatas.append(
                {
                    "paper_id": paper_id,
                    "source_paper_id": source_paper_id,
                    "chunk_index": index,
                    "title": document.get("title", "Untitled"),
                    "authors": "; ".join(document.get("authors") or []),
                    "year": str(document.get("year") or ""),
                    "source_sha256": source_sha256,
                    "section": section_label,
                    "section_heading": heading,
                    "json_path": self.settings.path_for_storage(path),
                }
            )
        collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
        from src.monitoring import activity_log as telemetry

        telemetry.emit(
            "index.paper",
            paper_id=paper_id,
            title=str(document.get("title", ""))[:120],
            chunks=len(chunks),
        )
        return len(chunks)

    def index_all_processed(self) -> int:
        total = 0
        for path in sorted(self.settings.processed_text_path.glob("*.json")):
            total += self.index_processed_file(path)
        return total

    def search(self, query: str, top_k: int = 5, section: str | None = None) -> list[dict[str, Any]]:
        """Retrieve nearest chunks for a user query, optionally within a section."""

        collection = self._load_collection()
        query_embedding = self._query_cache.get(query)
        if query_embedding is None:
            query_embedding = self.embedder.encode([query], is_query=True)[0]
            if len(self._query_cache) >= 256:  # bounded, drop-oldest
                self._query_cache.pop(next(iter(self._query_cache)))
            self._query_cache[query] = query_embedding
        query_kwargs: dict[str, Any] = {"query_embeddings": [query_embedding], "n_results": top_k}
        if section:
            # Restrict the search to chunks tagged with this canonical section.
            query_kwargs["where"] = {"section": section}
        result = collection.query(**query_kwargs)
        matches: list[dict[str, Any]] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for index, chunk_id in enumerate(ids):
            matches.append(
                {
                    "id": chunk_id,
                    "text": docs[index],
                    "metadata": metas[index],
                    "distance": distances[index] if index < len(distances) else None,
                }
            )
        return matches
