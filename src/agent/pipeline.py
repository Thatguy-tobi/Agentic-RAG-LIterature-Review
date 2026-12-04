"""Agentic retrieval and answer generation pipeline."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

import requests

from src.monitoring import activity_log as telemetry
from src.logic.citations import format_source, normalize_style
from src.settings import get_settings
from src.connections.gemini import GeminiJsonClient
from src.agent.prompts import build_generation_prompt, build_plan_prompt, build_reflect_prompt
from src.agent.query_rewriter import QueryTransformer
from src.connections.reranker import CrossEncoderReranker
from src.logic.sections import normalize_section
from src.connections.search_index import ChromaLiteratureStore


logger = logging.getLogger(__name__)


def format_history(history: list[dict[str, Any]] | None, limit: int = 6) -> str:
    """Render recent conversation turns into a compact prompt block.

    Returns an empty string when there is no history, so prompts stay clean for
    the first turn of a conversation.
    """

    if not history:
        return ""
    turns = history[-limit:]
    lines = []
    for turn in turns:
        role = str(turn.get("role", "")).strip().lower()
        speaker = "User" if role == "user" else "Assistant"
        content = str(turn.get("content", "")).strip()
        if content:
            lines.append(f"{speaker}: {content}")
    if not lines:
        return ""
    return "Recent conversation (for context):\n" + "\n".join(lines) + "\n\n"


def diversify_matches(
    ranked: list[dict[str, Any]], top_k: int, max_per_paper: int = 2
) -> list[dict[str, Any]]:
    """Keep at most ``max_per_paper`` chunks from any single paper.

    Sources then span multiple works instead of repeating one paper. If too few
    distinct papers exist to reach ``top_k``, backfill with the remaining
    best-ranked chunks so the caller always gets up to ``top_k`` results.
    """

    def paper_of(match: dict[str, Any]) -> str:
        meta = match.get("metadata") or {}
        return str(meta.get("paper_id") or meta.get("source_paper_id") or match.get("id") or "")

    selected: list[dict[str, Any]] = []
    taken: set[int] = set()
    counts: dict[str, int] = {}
    for match in ranked:
        pid = paper_of(match)
        if counts.get(pid, 0) >= max_per_paper:
            continue
        counts[pid] = counts.get(pid, 0) + 1
        selected.append(match)
        taken.add(id(match))
        if len(selected) >= top_k:
            return selected
    for match in ranked:  # backfill if diversity left us short
        if id(match) not in taken:
            selected.append(match)
            if len(selected) >= top_k:
                break
    return selected[:top_k]


class LocalGemmaGenerator:
    """Lazy local LLM wrapper for Gemma-family models.

    The model is intentionally loaded only when generation is requested. That
    keeps API startup fast on CPU-only machines and avoids failing the whole
    service if a GPU model is unavailable during frontend or ingestion tests.
    """

    def __init__(self, model_override: str | None = None) -> None:
        self.settings = get_settings()
        default_model = (
            self.settings.deploy_llm_model if self.settings.app_env.lower() == "production" else self.settings.local_llm_model
        )
        # An explicit override (used by the G-Tuning vs baseline comparison) takes
        # precedence over the env-configured model for every provider. Defaults to
        # None so normal operation is unchanged.
        self.model_override = model_override
        self.model_name = model_override or default_model
        self.provider = self.settings.local_llm_provider.lower()
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        # Token usage reported by the last Ollama call (for telemetry).
        self._last_usage: dict[str, Any] | None = None

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            if not torch.cuda.is_available():
                self._model.to("cpu")
            self._model.eval()
        return self._tokenizer, self._model

    def _generate_with_ollama(self, prompt: str, on_token: Callable[[str], None] | None = None) -> str:
        # Precedence: explicit override (evaluation) > Control Center runtime
        # override (no restart needed) > env-configured model.
        model_name = (
            self.model_override
            or telemetry.config_get("ollama_model")
            or self.settings.ollama_model
            or self.model_name
        )
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/generate"
        # num_ctx must comfortably exceed the RAG prompt (instructions + top-k
        # chunks); Ollama's small default truncates long prompts, which is one
        # observed cause of empty generations.
        options = {"temperature": 0.2, "num_predict": 500, "repeat_penalty": 1.3, "num_ctx": 8192}

        if on_token is None:
            response = requests.post(
                url,
                json={"model": model_name, "prompt": prompt, "stream": False, "options": options},
                timeout=self.settings.ollama_timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            text = str(payload.get("response") or "").strip()
            self._last_usage = {
                "prompt_tokens": payload.get("prompt_eval_count"),
                "output_tokens": payload.get("eval_count"),
                "done_reason": payload.get("done_reason"),
            }
            if not text:
                # Surface *why* Ollama produced nothing; done_reason distinguishes
                # context overflow ("length") from load/stop conditions.
                logger.warning(
                    "Ollama returned an empty response (model=%s, done_reason=%s, prompt_chars=%d)",
                    model_name,
                    payload.get("done_reason"),
                    len(prompt),
                )
            return text

        # Streaming: Ollama returns one JSON object per line. We accumulate the
        # text and report the running total through on_token after each chunk.
        accumulated: list[str] = []
        with requests.post(
            url,
            json={"model": model_name, "prompt": prompt, "stream": True, "options": options},
            timeout=self.settings.ollama_timeout_seconds,
            stream=True,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except ValueError:
                    continue
                chunk = payload.get("response") or ""
                if chunk:
                    accumulated.append(chunk)
                    on_token("".join(accumulated))
                if payload.get("done"):
                    self._last_usage = {
                        "prompt_tokens": payload.get("prompt_eval_count"),
                        "output_tokens": payload.get("eval_count"),
                        "done_reason": payload.get("done_reason"),
                    }
                    break
        text = "".join(accumulated).strip()
        if not text:
            logger.warning("Ollama stream produced no text (model=%s, prompt_chars=%d)", model_name, len(prompt))
        return text

    def _generate_with_llamacpp(self, prompt: str, on_token: Callable[[str], None] | None = None) -> str:
        """Generate via a llama.cpp `llama-server` /completion endpoint.

        Used when the model needs a runtime LoRA adapter (llama.cpp supports
        this; Ollama's Gemma 3n engine does not). Mirrors the Ollama path,
        including token streaming through on_token.
        """

        url = f"{self.settings.llamacpp_base_url.rstrip('/')}/completion"
        payload = {"prompt": prompt, "n_predict": 500, "temperature": 0.2, "stream": on_token is not None}

        if on_token is None:
            response = requests.post(url, json=payload, timeout=self.settings.ollama_timeout_seconds)
            response.raise_for_status()
            return str(response.json().get("content") or "").strip()

        accumulated: list[str] = []
        with requests.post(url, json=payload, timeout=self.settings.ollama_timeout_seconds, stream=True) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("data: "):
                    line = line[len("data: "):]
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                chunk = data.get("content") or ""
                if chunk:
                    accumulated.append(chunk)
                    on_token("".join(accumulated))
                if data.get("stop"):
                    break
        return "".join(accumulated).strip()

    def generate(
        self,
        question: str,
        contexts: list[dict[str, Any]],
        style: str = "apa",
        history: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        style = normalize_style(style)
        history_block = format_history(history)
        # Control Center prompt versioning: use the active override if one is set.
        active_prompt = telemetry.prompt_active("generation")
        instructions = active_prompt["body"] if active_prompt else None
        prompt_version = active_prompt["id"] if active_prompt else 0
        started = time.perf_counter()
        self._last_usage = None

        def dispatch(prompt: str) -> str:
            if self.provider == "llamacpp":
                return self._generate_with_llamacpp(prompt, on_token=on_token)
            if self.provider == "ollama":
                return self._generate_with_ollama(prompt, on_token=on_token)
            tokenizer, model = self._load()
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(model.device)
            output = model.generate(
                **inputs,
                max_new_tokens=400,
                do_sample=False,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
            )
            text = tokenizer.decode(output[0], skip_special_tokens=True)
            return text.split("Answer:", 1)[-1].strip()

        def usage() -> dict[str, Any]:
            return self._last_usage or {}

        try:
            prompt = build_generation_prompt(question, contexts, style, history_block, instructions)
            answer = dispatch(prompt)
            retried = False
            if not answer.strip():
                # An empty generation is a failure, not an answer. Long or noisy
                # prompts are the usual trigger for small local models, so retry
                # once with a reduced context before giving up.
                logger.warning("Empty generation for %r; retrying with reduced context", question[:80])
                retried = True
                reduced = [{**item, "text": str(item.get("text") or "")[:600]} for item in contexts[:3]]
                answer = dispatch(build_generation_prompt(question, reduced, style, history_block, instructions))
            if not answer.strip():
                telemetry.emit(
                    "generation.completed", status="error",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    provider=self.provider, model=self.model_name, prompt_chars=len(prompt),
                    prompt_version=prompt_version, retried=retried, empty=True, **usage(),
                )
                raise RuntimeError("the language model returned an empty answer twice")
            telemetry.emit(
                "generation.completed",
                duration_ms=(time.perf_counter() - started) * 1000,
                provider=self.provider, model=self.model_name, prompt_chars=len(prompt),
                output_chars=len(answer), prompt_version=prompt_version, retried=retried, **usage(),
            )
            return answer
        except Exception as exc:
            logger.warning("Local LLM generation unavailable: %s", exc)
            telemetry.emit(
                "generation.completed", status="error",
                duration_ms=(time.perf_counter() - started) * 1000,
                provider=self.provider, model=self.model_name,
                prompt_version=prompt_version, error=str(exc)[:300],
            )
            references = [item.get("reference") for item in contexts if item.get("reference")]
            reference_text = " ".join(references)
            return (
                "The retrieval layer found relevant sources, but the local Gemma generator is not available. "
                f"Use the listed source snippets to complete the answer. {reference_text}".strip()
            )


@dataclass
class AgenticRagPipeline:
    """Coordinate Gemini routing, DRAGON+ retrieval, and Gemma generation."""

    store: ChromaLiteratureStore | None = None
    transformer: QueryTransformer | None = None
    gemini: GeminiJsonClient | None = None
    generator: LocalGemmaGenerator | None = None
    reranker: CrossEncoderReranker | None = None

    def __post_init__(self) -> None:
        self.settings = get_settings()
        self.store = self.store or ChromaLiteratureStore()
        self.gemini = self.gemini or GeminiJsonClient()
        self.transformer = self.transformer or QueryTransformer(self.gemini)
        self.generator = self.generator or LocalGemmaGenerator()
        self.reranker = self.reranker or CrossEncoderReranker()

    async def plan(self, question: str, history: list[dict] | None = None) -> dict:
        """Route the question and rewrite it for retrieval in one Gemini call.

        Routing and query transformation used to be two sequential round-trips to
        Gemini for every question. Folding them into a single prompt halves the
        API usage and latency, which matters during a live demo on a rate-limited
        free tier. The merged fallback keeps the system working offline.
        """

        fallback = {
            "route": "rag",
            "needs_download": False,
            "reason": "Default to retrieval augmented answering.",
            "boolean_query": question,
            "research_intent": "general literature search",
            "clarifying_question": "",
            "section": "",
        }
        prompt = build_plan_prompt(question, format_history(history))
        result = await self.gemini.generate_json(prompt, fallback=fallback)
        if not isinstance(result, dict):
            return fallback
        return {**fallback, **result}

    async def reflect(self, question: str, snippets: list[dict[str, Any]]) -> dict:
        """Reflection step of the ReAct loop: are the snippets enough to answer?

        Returns whether the retrieved evidence is sufficient and, if not, a
        refined search query to fill the gap. The fallback assumes sufficiency so
        that when Gemini is unavailable the loop simply stops after one pass.
        """

        fallback = {
            "sufficient": True,
            "reason": "Reflection unavailable; using the current evidence.",
            "missing": "",
            "refined_query": "",
        }
        context = "\n\n".join(
            f"[{index + 1}] {(item.get('text') or '')[:500]}" for index, item in enumerate(snippets)
        ) or "(no snippets retrieved yet)"
        prompt = build_reflect_prompt(question, context)
        result = await self.gemini.generate_json(prompt, fallback=fallback)
        if not isinstance(result, dict):
            return fallback
        return {**fallback, **result}

    async def answer(
        self,
        question: str,
        top_k: int = 5,
        plan: dict | None = None,
        citation_style: str = "apa",
        history: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_step: Callable[[str], None] | None = None,
    ) -> dict:
        answer_started = time.perf_counter()
        # The caller (e.g. the research job) may have already produced the plan,
        # so reuse it and avoid a second Gemini call.
        plan = plan or await self.plan(question, history=history)
        style = normalize_style(citation_style)

        # Agentic routing, step 1: if the question is too vague to answer well,
        # return a clarifying question instead of guessing from weak retrieval.
        if plan.get("route") == "clarify":
            clarifying_question = (
                plan.get("clarifying_question")
                or "Could you clarify what specifically you would like to know?"
            )
            telemetry.emit(
                "answer.completed",
                duration_ms=(time.perf_counter() - answer_started) * 1000,
                question=question[:300], route="clarify", sources=0, iterations=0, style=style,
            )
            return {
                "answer": clarifying_question,
                "sources": [],
                "route": {
                    "route": "clarify",
                    "needs_download": plan.get("needs_download"),
                    "reason": plan.get("reason"),
                },
                "transformed_query": {
                    "boolean_query": plan.get("boolean_query"),
                    "research_intent": plan.get("research_intent"),
                },
                "needs_clarification": True,
                "citation_style": style,
            }

        # Two-stage retrieval inside an agentic ReAct loop. Each iteration:
        #   1. DRAGON+ bi-encoder fetches a candidate pool (recall),
        #   2. the cross-encoder re-ranks the accumulated pool against the natural
        #      question (precision),
        #   3. a reflection step judges whether the evidence is sufficient and, if
        #      not, proposes a refined query for the next iteration.
        # The loop stops when the evidence is sufficient, no better query is
        # found, or the iteration cap is reached. It degrades to a single pass
        # when the loop is disabled or reflection is unavailable. All blocking
        # model work runs in worker threads to keep the event loop responsive.
        # Runtime toggles: the Control Center can flip these without a restart;
        # they fall back to the env-configured values.
        rerank_on = bool(self.reranker and self.reranker.enabled) and telemetry.config_flag(
            "enable_reranker", self.settings.enable_reranker
        )
        candidate_k = max(top_k, self.settings.rerank_candidates) if rerank_on else top_k
        agent_loop_on = telemetry.config_flag("enable_agent_loop", self.settings.enable_agent_loop)
        max_iters = max(1, self.settings.agent_max_iterations if agent_loop_on else 1)

        # Section-aware retrieval: if the agent judged the question to target a
        # specific part of papers (e.g. results), restrict retrieval to chunks
        # tagged with that section, falling back to the whole library if the
        # filter finds nothing (e.g. older index without section metadata).
        section = normalize_section(plan.get("section"))
        if section and on_step:
            on_step(f"Focusing on the '{section}' section of papers.")

        search_query = plan.get("boolean_query") or question
        pool: dict[str, dict[str, Any]] = {}
        agent_trace: list[dict[str, Any]] = []

        # Cross-encoder scores are cached by chunk id so each ReAct iteration
        # only pays inference for newly retrieved candidates, not the whole
        # accumulated pool again.
        rerank_scores: dict[str, float] = {}

        def _distance_order(pool_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return sorted(
                pool_list,
                key=lambda match: match.get("distance") if match.get("distance") is not None else float("inf"),
            )

        async def rank_pool() -> list[dict[str, Any]]:
            pool_list = list(pool.values())
            if rerank_on and pool_list:
                new_items = [m for m in pool_list if str(m.get("id")) not in rerank_scores]
                if new_items:
                    try:
                        scores = await asyncio.to_thread(
                            self.reranker.score, question, [m.get("text", "") for m in new_items]
                        )
                        for match, raw_score in zip(new_items, scores):
                            rerank_scores[str(match.get("id"))] = float(raw_score)
                    except Exception as exc:
                        logger.warning("Cross-encoder unavailable, using bi-encoder order: %s", exc)
                        return diversify_matches(_distance_order(pool_list), top_k)
                for match in pool_list:
                    match["rerank_score"] = rerank_scores.get(str(match.get("id")))
                ranked = sorted(
                    pool_list,
                    key=lambda match: match.get("rerank_score") if match.get("rerank_score") is not None else float("-inf"),
                    reverse=True,
                )
            else:
                ranked = _distance_order(pool_list)
            return diversify_matches(ranked, top_k)

        matches: list[dict[str, Any]] = []
        for iteration in range(1, max_iters + 1):
            if on_step:
                on_step(f"Searching (step {iteration}): {search_query}")
            retrieval_started = time.perf_counter()
            candidates = await asyncio.to_thread(self.store.search, search_query, candidate_k, section)
            if section and not candidates:
                # The section filter matched nothing; retry across all sections.
                candidates = await asyncio.to_thread(self.store.search, search_query, candidate_k, None)
            for candidate in candidates:
                candidate_id = candidate.get("id")
                if candidate_id and candidate_id not in pool:
                    pool[candidate_id] = candidate
            matches = await rank_pool()
            telemetry.emit(
                "retrieval.executed",
                duration_ms=(time.perf_counter() - retrieval_started) * 1000,
                iteration=iteration,
                query=search_query[:300],
                k=top_k,
                section=section or "",
                candidates=len(candidates),
                pool=len(pool),
                reranker=rerank_on,
                results=[
                    {
                        "id": str(match.get("id"))[:80],
                        "paper": str((match.get("metadata") or {}).get("title", ""))[:90],
                        "section": (match.get("metadata") or {}).get("section", ""),
                        "distance": match.get("distance"),
                        "rerank_score": match.get("rerank_score"),
                    }
                    for match in matches
                ],
            )

            if iteration >= max_iters:
                break

            reflection = await self.reflect(question, matches)
            telemetry.emit(
                "reflection.decided",
                iteration=iteration,
                sufficient=bool(reflection.get("sufficient")),
                refined_query=(reflection.get("refined_query") or "")[:200],
                reason=(reflection.get("reason") or "")[:200],
            )
            agent_trace.append(
                {
                    "iteration": iteration,
                    "query": search_query,
                    "sufficient": bool(reflection.get("sufficient")),
                    "reason": reflection.get("reason", ""),
                    "refined_query": reflection.get("refined_query", ""),
                }
            )
            if reflection.get("sufficient"):
                if on_step:
                    on_step("Evidence looks sufficient; composing the answer.")
                break
            refined = (reflection.get("refined_query") or "").strip()
            if not refined or refined.lower() == search_query.lower():
                if on_step:
                    on_step("No better query available; composing the answer.")
                break
            if on_step:
                missing = reflection.get("reason") or reflection.get("missing") or "refining the search"
                on_step(f"Evidence incomplete ({missing}); refining the search.")
            search_query = refined

        # Attach a stable index and the chosen-style citation markers to each
        # match before generation, so both the prompt and the Sources panel use
        # exactly the same citations.
        cited: list[dict[str, Any]] = []
        for index, match in enumerate(matches, start=1):
            metadata = match.get("metadata") or {}
            formatted = format_source(
                style, index, metadata.get("authors"), metadata.get("year"), metadata.get("title")
            )
            cited.append({**match, "index": index, "in_text": formatted["in_text"], "reference": formatted["reference"]})

        answer = await asyncio.to_thread(self.generator.generate, question, cited, style, history, on_token)
        sources = []
        for item in cited:
            metadata = item.get("metadata") or {}
            sources.append(
                {
                    "index": item["index"],
                    "title": metadata.get("title", "Untitled"),
                    "authors": metadata.get("authors", ""),
                    "citation": item["in_text"],
                    "reference": item["reference"],
                    "year": metadata.get("year", ""),
                    "section": metadata.get("section", ""),
                    "chunk": item.get("text", ""),
                    "distance": item.get("distance"),
                    "rerank_score": item.get("rerank_score"),
                    "json_path": metadata.get("json_path", ""),
                }
            )
        # Re-split the merged plan back into the original response shape so the
        # API and frontend consumers see the same fields as before.
        route = {
            "route": plan.get("route"),
            "needs_download": plan.get("needs_download"),
            "reason": plan.get("reason"),
        }
        transformed = {
            "boolean_query": plan.get("boolean_query"),
            "research_intent": plan.get("research_intent"),
        }
        telemetry.emit(
            "answer.completed",
            duration_ms=(time.perf_counter() - answer_started) * 1000,
            question=question[:300],
            route=plan.get("route"),
            sources=len(sources),
            iterations=len(agent_trace) + 1,
            style=style,
        )
        return {
            "answer": answer,
            "sources": sources,
            "route": route,
            "transformed_query": transformed,
            "citation_style": style,
            "agent_trace": agent_trace,
        }
