# System Architecture (Figure 3.1) — draw.io build notes

The architecture diagram is an informal block diagram, so build it in
**draw.io (diagrams.net)** and export to **SVG**. Suggested layout (left → right):

## Layers / blocks
1. **User layer**
   - Web Browser

2. **Presentation layer — Flask Frontend (Render)**
   - Auth & accounts, Gemini-style Chat UI, SSE proxy, Export, Citation-graph page
   - SQLite (users + conversations) on a persistent disk

3. **Application/API layer — FastAPI Backend (RunPod GPU)**
   - REST API (`/query`, `/research/start`, `/graph`, `/ingest`)
   - Async job manager + SSE progress streaming
   - Shared-secret auth (X-API-Key)

4. **Core Agentic RAG pipeline**
   - Plan/Route (Gemini) → optional Fetch (Scraper → GROBID → embed) →
     ReAct loop [DRAGON+ retrieve → Cross-encoder rerank → Reflect (Gemini)] →
     Generate (Local LLM) with citations

5. **Data layer**
   - ChromaDB vector store (DRAGON+ embeddings) on the network volume

6. **External services**
   - Gemini API (routing, query transform, reflection, judging)
   - arXiv / Semantic Scholar (paper discovery)
   - GROBID (PDF → structured TEI/JSON)
   - Local LLM: Gemma 4 (Ollama or transformers) — your G-Tuned model

## Arrows (data flow)
Browser → Flask (HTTPS) → FastAPI (HTTPS + X-API-Key) → Pipeline →
{ChromaDB, Gemini, GROBID, arXiv/S2, Local LLM}. Answer + sources stream back
to the browser over SSE.

## Style tips
- Group each layer in a labelled container; use one accent colour per layer.
- Put the three external clouds (Gemini, Sources, GROBID) on the right edge.
- Export as SVG (vector) for the thesis; keep a PNG fallback for Word.
