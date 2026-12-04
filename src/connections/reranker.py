"""Cross-encoder re-ranking for two-stage retrieval.

DRAGON+ is a bi-encoder: it embeds the query and each passage independently,
which is fast and gives good recall, but it never lets the query and passage
"see" each other. A cross-encoder instead reads the (query, passage) pair
jointly and outputs a single relevance score, which is more precise but too slow
to run over the whole collection.

The standard fix is two-stage retrieval: the bi-encoder fetches a larger
candidate pool cheaply, then the cross-encoder re-orders only those candidates
and we keep the best top-k. This module implements the second stage. If the
cross-encoder model cannot be loaded (e.g. offline), it degrades gracefully to
the original bi-encoder order so answering never breaks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from src.settings import get_settings
from src.logic.file_helpers import batched

logger = logging.getLogger(__name__)


@dataclass
class CrossEncoderReranker:
    """Re-score retrieved chunks with a cross-encoder relevance model."""

    model_name: str | None = None
    device: str | None = None
    enabled: bool | None = None

    def __post_init__(self) -> None:
        settings = get_settings()
        self.model_name = self.model_name or settings.reranker_model
        self.device = self.device or settings.embedding_device
        if self.enabled is None:
            self.enabled = settings.enable_reranker
        self._tokenizer: Any | None = None
        self._model: Any | None = None

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device or "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self._resolve_device())
            self._model.eval()
        return self._tokenizer, self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return a relevance score for each (query, passage) pair."""

        import torch

        tokenizer, model = self._load()
        scores: list[float] = []
        for batch in batched(passages, 16):
            encoded = tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = model(**encoded).logits
                batch_scores = logits.squeeze(-1).detach().cpu().tolist()
            if isinstance(batch_scores, float):  # single-item batch collapses to a scalar
                batch_scores = [batch_scores]
            scores.extend(batch_scores)
        return scores

    def rerank(self, query: str, matches: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        """Re-order candidate matches by cross-encoder score and keep top_k.

        Falls back to the incoming (bi-encoder) order if reranking is disabled or
        the model is unavailable, so retrieval is never blocked by this stage.
        """

        if not self.enabled or not matches:
            return matches[:top_k]
        try:
            scores = self.score(query, [match.get("text", "") for match in matches])
        except Exception as exc:
            logger.warning("Cross-encoder reranker unavailable, using bi-encoder order: %s", exc)
            return matches[:top_k]

        for match, raw_score in zip(matches, scores):
            match["rerank_score"] = float(raw_score)
        ranked = sorted(matches, key=lambda match: match.get("rerank_score", float("-inf")), reverse=True)
        return ranked[:top_k]
