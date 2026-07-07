/* RAG Control Center SPA. Vanilla JS over the /admin/api proxy. */

const content = document.querySelector("#cc-content");
const alertsBox = document.querySelector("#cc-alerts");
const title = document.querySelector("#cc-title");
const rangeSelect = document.querySelector("#cc-range");
const liveButton = document.querySelector("#cc-live");
const liveLabel = document.querySelector("#cc-live-label");
const refreshButton = document.querySelector("#cc-refresh");

let live = true;
let feedSource = null;
let currentSection = "overview";

const SECTION_TITLES = {
  overview: "Overview", documents: "Documents", retrieval: "Retrieval",
  generation: "Generation", evaluation: "Evaluation", analytics: "Analytics",
  observability: "Observability", administration: "Administration",
};

async function api(path, options = {}) {
  const response = await fetch(`/admin/api/${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

function since() {
  const seconds = parseInt(rangeSelect.value, 10);
  return seconds ? (Date.now() / 1000 - seconds).toFixed(0) : 0;
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function card(heading) {
  const box = el("div", "cc-card");
  if (heading) box.appendChild(el("h3", "", heading));
  return box;
}

function fmtTime(ts) {
  return new Date(ts * 1000).toLocaleTimeString([], { hour12: false });
}

function fmtDate(ts) {
  return new Date(ts * 1000).toLocaleString([], { hour12: false, month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function fmtMs(ms) {
  if (ms == null) return "–";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
}

function fmtBytes(bytes) {
  const units = ["B", "KB", "MB", "GB"];
  let index = 0;
  while (bytes >= 1024 && index < units.length - 1) { bytes /= 1024; index += 1; }
  return `${bytes.toFixed(index ? 1 : 0)}${units[index]}`;
}

function table(headers, rows, onRowClick) {
  const wrap = el("div", "cc-table-wrap");
  const tbl = el("table", "cc-table");
  const thead = el("thead");
  const headRow = el("tr");
  headers.forEach((h) => headRow.appendChild(el("th", "", h)));
  thead.appendChild(headRow);
  const tbody = el("tbody");
  rows.forEach((cells) => {
    const tr = el("tr", onRowClick ? "clickable" : "");
    cells.slice(0, headers.length).forEach((cell) => {
      const td = el("td");
      if (cell instanceof Node) td.appendChild(cell);
      else td.textContent = cell == null ? "" : String(cell);
      tr.appendChild(td);
    });
    if (onRowClick) tr.addEventListener("click", () => onRowClick(cells));
    tbody.appendChild(tr);
  });
  tbl.appendChild(thead);
  tbl.appendChild(tbody);
  wrap.appendChild(tbl);
  if (!rows.length) wrap.appendChild(el("div", "cc-empty", "No data in this range."));
  return wrap;
}

function badge(text, kind) {
  return el("span", `cc-badge ${kind || ""}`, text);
}

function barCell(percent) {
  const bar = el("div", "cc-bar");
  const fill = document.createElement("i");
  fill.style.width = `${Math.max(2, Math.min(100, percent))}%`;
  bar.appendChild(fill);
  return bar;
}

function drawBars(canvas, values, labels) {
  const ctx = canvas.getContext("2d");
  const width = (canvas.width = canvas.clientWidth * 2);
  const height = (canvas.height = 240);
  ctx.clearRect(0, 0, width, height);
  const max = Math.max(...values, 1);
  const barWidth = width / Math.max(values.length, 1);
  const accent = getComputedStyle(document.documentElement).getPropertyValue("--primary").trim() || "#f0b451";
  values.forEach((value, index) => {
    const barHeight = (value / max) * (height - 46);
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(index * barWidth + barWidth * 0.18, height - 26 - barHeight, barWidth * 0.64, barHeight);
    ctx.globalAlpha = 0.65;
    ctx.fillStyle = "#a89f8a";
    ctx.font = "18px monospace";
    ctx.textAlign = "center";
    if (labels[index] !== undefined) ctx.fillText(String(labels[index]), index * barWidth + barWidth / 2, height - 8);
    if (value) ctx.fillText(String(value), index * barWidth + barWidth / 2, height - 32 - barHeight);
    ctx.globalAlpha = 1;
  });
}

/* ------------------------------------------------------------- sections */

async function renderOverview() {
  const [health, kpis] = await Promise.all([api("health"), api(`kpis?since=${since()}`)]);
  content.innerHTML = "";

  const probes = el("div", "cc-grid cols-3");
  Object.entries(health).forEach(([name, probe]) => {
    const box = card();
    const row = el("div", "cc-status");
    row.appendChild(el("span", `cc-status-dot ${probe.status}`));
    const info = el("div");
    info.appendChild(el("div", "cc-status-name", name));
    info.appendChild(el("div", "cc-status-detail", probe.detail || ""));
    row.appendChild(info);
    box.appendChild(row);
    probes.appendChild(box);
  });
  content.appendChild(probes);

  const tiles = el("div", "cc-grid cols-4");
  const storageTotal = Object.values(kpis.storage || {}).reduce((a, b) => a + b, 0);
  const tileData = [
    ["Indexed papers", kpis.papers, `${kpis.chunks} chunks`],
    ["Queries", kpis.queries, "answers in range"],
    ["Answer latency", fmtMs(kpis.answer.p50), `p95 ${fmtMs(kpis.answer.p95)} · n=${kpis.answer.count}`],
    ["Retrieval latency", fmtMs(kpis.retrieval.p50), `p95 ${fmtMs(kpis.retrieval.p95)}`],
    ["Generation latency", fmtMs(kpis.generation.p50), `p95 ${fmtMs(kpis.generation.p95)}`],
    ["Storage", fmtBytes(storageTotal), `chroma ${fmtBytes(kpis.storage.chroma || 0)}`],
    ["Gemini calls", kpis.gemini_calls, `~$${kpis.gemini_cost_estimate} est.`],
    ["Errors", kpis.errors, `${kpis.events} events · ${kpis.active_jobs} active jobs`],
  ];
  tileData.forEach(([label, value, sub]) => {
    const box = card(label);
    box.appendChild(el("div", "cc-kpi-value", String(value)));
    box.appendChild(el("div", "cc-kpi-sub", sub));
    tiles.appendChild(box);
  });
  content.appendChild(tiles);

  const feedCard = card("Live activity");
  const feed = el("div", "cc-feed");
  feed.id = "cc-feed";
  feedCard.appendChild(feed);
  content.appendChild(feedCard);

  const seed = await api("events?limit=20");
  seed.events.forEach((event) => feed.appendChild(feedRow(event)));
  startFeed(feed);
}

function feedRow(event) {
  const row = el("div", "cc-feed-row");
  row.appendChild(el("span", "cc-feed-time", fmtTime(event.ts)));
  row.appendChild(el("span", "cc-feed-kind", event.kind));
  const payload = event.payload || {};
  const info = payload.question || payload.query || payload.title || payload.error || payload.model || payload.path || "";
  row.appendChild(el("span", "cc-feed-info", String(info).slice(0, 120)));
  row.appendChild(badge(event.status, event.status === "ok" ? "ok" : "error"));
  return row;
}

function startFeed(feed) {
  stopFeed();
  if (!live) return;
  feedSource = new EventSource("/admin/api/events/stream");
  feedSource.onmessage = (message) => {
    if (!live) return;
    const event = JSON.parse(message.data);
    feed.prepend(feedRow(event));
    while (feed.children.length > 40) feed.lastChild.remove();
  };
}

function stopFeed() {
  if (feedSource) { feedSource.close(); feedSource = null; }
}

async function renderDocuments() {
  const data = await api("documents");
  content.innerHTML = "";
  const box = card(`Library — ${data.documents.length} papers`);
  const rows = data.documents.map((doc) => {
    const actions = el("div", "cc-actions");
    const reindex = el("button", "", "Re-index");
    reindex.addEventListener("click", async (event) => {
      event.stopPropagation();
      reindex.textContent = "…";
      try { const r = await api(`documents/${encodeURIComponent(doc.file)}/reindex`, { method: "POST" });
        reindex.textContent = `✓ ${r.indexed_chunks}`; } catch { reindex.textContent = "failed"; }
    });
    const del = el("button", "danger", "Delete");
    del.addEventListener("click", async (event) => {
      event.stopPropagation();
      if (!window.confirm(`Delete "${doc.title}" from the library and index?`)) return;
      await api(`documents/${encodeURIComponent(doc.file)}`, { method: "DELETE" });
      renderDocuments();
    });
    actions.appendChild(reindex);
    actions.appendChild(del);
    return [doc.title, doc.year, doc.sections, doc.chunks_indexed,
            barCell(doc.quality * 100), (doc.quality * 100).toFixed(0) + "%", actions];
  });
  box.appendChild(table(["Title", "Year", "Sections", "Chunks", "Quality", "", "Actions"], rows));
  content.appendChild(box);
}

async function renderRetrieval() {
  content.innerHTML = "";

  const play = card("Retrieval playground");
  const form = el("div", "cc-form");
  form.innerHTML = `
    <label class="grow">Question<input id="pg-q" placeholder="what is hybrid retrieval"></label>
    <label>k<input id="pg-k" type="number" value="5" min="1" max="20" style="min-width:70px"></label>
    <label>Section<select id="pg-section"><option value="">any</option>
      <option>abstract</option><option>introduction</option><option>related_work</option>
      <option>method</option><option>experiment</option><option>results</option>
      <option>discussion</option><option>conclusion</option></select></label>
    <label>Reranker<select id="pg-rerank"><option value="true">on</option><option value="false">off</option></select></label>
    <button id="pg-run" type="button">Search</button>`;
  play.appendChild(form);
  const playResults = el("div");
  play.appendChild(playResults);
  content.appendChild(play);

  form.querySelector("#pg-run").addEventListener("click", async () => {
    playResults.innerHTML = "";
    playResults.appendChild(el("div", "cc-empty", "Searching…"));
    try {
      const body = {
        question: form.querySelector("#pg-q").value,
        k: parseInt(form.querySelector("#pg-k").value, 10),
        section: form.querySelector("#pg-section").value,
        use_reranker: form.querySelector("#pg-rerank").value === "true",
      };
      const data = await api("playground", { method: "POST", body });
      playResults.innerHTML = "";
      playResults.appendChild(table(
        ["Paper", "Section", "Distance", "Rerank", "Chunk"],
        data.results.map((r) => [r.title, r.section, r.distance?.toFixed(3), r.rerank_score?.toFixed(2) ?? "–",
                                 el("span", "muted", r.text)])));
    } catch (error) {
      playResults.innerHTML = "";
      playResults.appendChild(el("div", "cc-empty", `Search failed: ${error.message}`));
    }
  });

  const history = card("Query history (click a row for the full trace)");
  const data = await api(`queries?since=${since()}`);
  history.appendChild(table(
    ["Time", "Question", "Route", "Sources", "Iterations", "Duration"],
    data.queries.map((q) => [fmtDate(q.ts), (q.payload.question || "").slice(0, 90), q.payload.route,
                             q.payload.sources, q.payload.iterations, fmtMs(q.duration_ms), q.trace_id]),
    (cells) => showTrace(cells[6], history)));
  content.appendChild(history);
}

async function showTrace(traceId, container) {
  const existing = container.querySelector(".cc-detail");
  if (existing) existing.remove();
  const detail = el("div", "cc-detail");
  detail.appendChild(el("h3", "", `Trace ${traceId}`));
  const data = await api(`traces/${traceId}`);
  data.events.reverse().forEach((event) => {
    const head = el("div");
    head.appendChild(badge(event.kind, "accent"));
    head.appendChild(el("span", "muted", `  ${fmtMs(event.duration_ms)}  `));
    head.appendChild(badge(event.status, event.status === "ok" ? "ok" : "error"));
    detail.appendChild(head);
    if (event.kind === "retrieval.executed" && event.payload.results) {
      detail.appendChild(table(["Paper", "Section", "Distance", "Rerank"],
        event.payload.results.map((r) => [r.paper, r.section, r.distance?.toFixed(3), r.rerank_score?.toFixed(2) ?? "–"])));
    } else {
      const json = el("div", "cc-json", JSON.stringify(event.payload, null, 1).slice(0, 1200));
      detail.appendChild(json);
    }
  });
  container.appendChild(detail);
}

async function renderGeneration() {
  content.innerHTML = "";
  const data = await api(`generations?since=${since()}`);
  const box = card("Generations (click two rows to compare)");
  const selected = [];
  box.appendChild(table(
    ["Time", "Model", "Status", "Duration", "Prompt", "Output", "Tokens", "Retried", "Version"],
    data.generations.map((g) => [
      fmtDate(g.ts), g.payload.model || g.payload.provider,
      badge(g.status, g.status === "ok" ? "ok" : "error"),
      fmtMs(g.duration_ms),
      g.payload.prompt_chars ? `${g.payload.prompt_chars}ch` : "–",
      g.payload.output_chars ? `${g.payload.output_chars}ch` : (g.payload.empty ? "EMPTY" : "–"),
      g.payload.output_tokens ? `${g.payload.prompt_tokens || "?"}→${g.payload.output_tokens}` : "–",
      g.payload.retried ? "yes" : "", g.payload.prompt_version || 0, g,
    ]),
    (cells) => {
      selected.push(cells[9]);
      if (selected.length === 2) {
        showComparison(selected[0], selected[1], box);
        selected.length = 0;
      }
    }));
  content.appendChild(box);
}

function showComparison(a, b, container) {
  const existing = container.querySelector(".cc-detail");
  if (existing) existing.remove();
  const detail = el("div", "cc-detail");
  detail.appendChild(el("h3", "", "Side-by-side"));
  const grid = el("div", "cc-grid cols-2");
  [a, b].forEach((event) => {
    const half = card(`${fmtDate(event.ts)} · ${event.payload.model || ""}`);
    half.appendChild(el("div", "cc-json", JSON.stringify(event.payload, null, 1)));
    grid.appendChild(half);
  });
  detail.appendChild(grid);
  container.appendChild(detail);
}

async function renderEvaluation() {
  content.innerHTML = "";

  const run = card("Run evaluations");
  const form = el("div", "cc-form");
  form.innerHTML = `
    <label>k<input id="ev-k" type="number" value="5" style="min-width:70px"></label>
    <label>Limit<input id="ev-limit" type="number" value="30" style="min-width:80px"></label>
    <label>Judge<select id="ev-judge"><option value="false">off</option><option value="true">on (Gemini)</option></select></label>
    <button id="ev-run" type="button">Run retrieval eval</button>
    <label>G-Tuned model<input id="cmp-model" placeholder="gemma4-e4b-gtuned"></label>
    <button id="cmp-run" type="button">Run comparison</button>
    <span id="ev-status" class="cc-note"></span>`;
  run.appendChild(form);
  content.appendChild(run);

  const status = form.querySelector("#ev-status");
  form.querySelector("#ev-run").addEventListener("click", async () => {
    const body = { k: +form.querySelector("#ev-k").value, limit: +form.querySelector("#ev-limit").value,
                   judge: form.querySelector("#ev-judge").value === "true" };
    const r = await api("eval/run", { method: "POST", body });
    status.textContent = `Evaluation started (job ${r.job_id.slice(0, 8)}…) — refresh in a few minutes.`;
  });
  form.querySelector("#cmp-run").addEventListener("click", async () => {
    const model = form.querySelector("#cmp-model").value.trim();
    if (!model) { status.textContent = "Enter the G-Tuned model name first."; return; }
    const r = await api("compare/run", { method: "POST", body: { gtuned: model } });
    status.textContent = `Comparison started (job ${r.job_id.slice(0, 8)}…) — both models must be servable.`;
  });

  const history = await api("eval/history");
  const feedback = (await api(`kpis?since=0`)).feedback;

  const fb = card("User feedback");
  fb.appendChild(el("div", "cc-kpi-value", `👍 ${feedback.up}   👎 ${feedback.down}`));
  if (feedback.recent.length) {
    fb.appendChild(table(["Time", "Rating", "Question"],
      feedback.recent.map((f) => [fmtDate(f.ts), f.rating > 0 ? "👍" : "👎", f.question])));
  }
  content.appendChild(fb);

  const hist = card("Evaluation history");
  if (!history.runs.length) hist.appendChild(el("div", "cc-empty", "No stored runs yet — run one above."));
  history.runs.forEach((run) => {
    const detail = el("details");
    const summary = el("summary");
    const retrieval = run.report.retrieval || {};
    const two = retrieval.two_stage || retrieval.bi_encoder || {};
    const label = run.kind === "comparison"
      ? `comparison · base=${run.report.baseline_model} vs gtuned=${run.report.gtuned_model}`
      : `evaluation · Hit@k ${two.hit_at_k ?? "?"} · MRR ${two.mrr ?? "?"}`;
    summary.textContent = `${fmtDate(run.ts)} — ${label}`;
    detail.appendChild(summary);
    detail.appendChild(el("div", "cc-json", JSON.stringify(run.report, null, 1)));
    hist.appendChild(detail);
  });
  content.appendChild(hist);
}

async function renderAnalytics() {
  content.innerHTML = "";
  const data = await api(`analytics?since=${since()}`);

  const volume = card("Answered queries per day (14d)");
  const canvas = el("canvas", "cc-chart");
  volume.appendChild(canvas);
  content.appendChild(volume);
  requestAnimationFrame(() => drawBars(canvas,
    data.volume.map((d) => d.n), data.volume.map((d) => d.day.slice(5))));

  const stages = card("Per-stage latency (p50 / p95)");
  stages.appendChild(table(["Stage", "p50", "p95", "avg", "count"],
    Object.entries(data.stage_latency).map(([stage, stat]) =>
      [stage, fmtMs(stat.p50), fmtMs(stat.p95), fmtMs(stat.avg), stat.count])));
  content.appendChild(stages);

  const grid = el("div", "cc-grid cols-2");
  const papers = card("Most-retrieved papers");
  const maxHits = Math.max(...data.top_papers.map((p) => p.hits), 1);
  papers.appendChild(table(["Paper", "Hits", ""],
    data.top_papers.map((p) => [p.paper, p.hits, barCell((p.hits / maxHits) * 100)])));
  grid.appendChild(papers);

  const sections = card("Section-filter usage");
  const entries = Object.entries(data.section_usage);
  sections.appendChild(entries.length
    ? table(["Section", "Uses"], entries.map(([k, v]) => [k, v]))
    : el("div", "cc-empty", "No section-filtered queries in this range."));
  grid.appendChild(sections);
  content.appendChild(grid);
}

async function renderObservability() {
  content.innerHTML = "";

  const filter = card("Event stream");
  const form = el("div", "cc-form");
  form.innerHTML = `
    <label>Kind<input id="ob-kind" placeholder="e.g. generation.%"></label>
    <label>Status<select id="ob-status"><option value="">any</option><option>ok</option><option>error</option></select></label>
    <button id="ob-apply" type="button">Apply</button>`;
  filter.appendChild(form);
  const list = el("div");
  filter.appendChild(list);
  content.appendChild(filter);

  async function load() {
    const kind = form.querySelector("#ob-kind").value;
    const status = form.querySelector("#ob-status").value;
    const params = new URLSearchParams({ since: since(), limit: 150 });
    if (kind) params.set("kind", kind.includes("%") ? kind : `${kind}%`);
    if (status) params.set("status", status);
    const data = await api(`events?${params}`);
    list.innerHTML = "";
    list.appendChild(table(["Time", "Kind", "Status", "Duration", "Trace", "Payload"],
      data.events.map((event) => [fmtTime(event.ts), event.kind,
        badge(event.status, event.status === "ok" ? "ok" : "error"), fmtMs(event.duration_ms),
        el("span", "muted", (event.trace_id || "").slice(0, 10)),
        el("span", "muted", JSON.stringify(event.payload).slice(0, 110))])));
  }
  form.querySelector("#ob-apply").addEventListener("click", load);
  await load();

  const jobs = await api("jobs");
  const jobsCard = card("Jobs");
  if (jobs.active.length) {
    jobsCard.appendChild(el("h3", "", "Active"));
    jobsCard.appendChild(table(["Job", "Status", "Stage", "Message"],
      jobs.active.map((j) => [j.job_id.slice(0, 10), j.status, j.stage, j.message])));
  }
  jobsCard.appendChild(table(["Started", "Kind", "Status", "Message"],
    jobs.history.map((j) => [fmtDate(j.created_ts), j.kind,
      badge(j.status, j.status === "complete" ? "ok" : j.status === "failed" ? "error" : ""), j.message])));
  content.appendChild(jobsCard);

  const errors = await api(`errors?since=${since()}`);
  const errCard = card("Error groups");
  errCard.appendChild(table(["Kind", "Error", "Count", "Last seen"],
    errors.groups.map((g) => [g.kind, g.error, g.n, fmtDate(g.last_ts)])));
  content.appendChild(errCard);
}

async function renderAdministration() {
  content.innerHTML = "";
  const [config, prompts, embedding] = await Promise.all([api("config"), api("prompts"), api("embedding")]);

  const cfg = card("Runtime configuration (applies without restart)");
  const form = el("div", "cc-form");
  const eff = config.effective;
  form.innerHTML = `
    <label>Ollama model<input id="cf-model" value="${config.overrides.ollama_model || ""}" placeholder="${eff.ollama_model}"></label>
    <label>Reranker<select id="cf-rerank"><option value="">env (${eff.enable_reranker})</option><option value="true">on</option><option value="false">off</option></select></label>
    <label>Agent loop<select id="cf-loop"><option value="">env (${eff.enable_agent_loop})</option><option value="true">on</option><option value="false">off</option></select></label>
    <label>$/Gemini call<input id="cf-cost" value="${config.overrides.cost_per_gemini_call || ""}" placeholder="0.0005" style="min-width:90px"></label>
    <button id="cf-save" type="button">Save</button>
    <button id="cf-rotate" type="button">Rotate API key</button>
    <span id="cf-status" class="cc-note"></span>`;
  ["cf-rerank", "cf-loop"].forEach((id, i) => {
    const key = i === 0 ? "enable_reranker" : "enable_agent_loop";
    if (config.overrides[key] !== undefined) form.querySelector(`#${id}`).value = config.overrides[key];
  });
  cfg.appendChild(form);
  content.appendChild(cfg);

  const statusNote = form.querySelector("#cf-status");
  form.querySelector("#cf-save").addEventListener("click", async () => {
    await api("config", { method: "PUT", body: {
      ollama_model: form.querySelector("#cf-model").value,
      enable_reranker: form.querySelector("#cf-rerank").value,
      enable_agent_loop: form.querySelector("#cf-loop").value,
      cost_per_gemini_call: form.querySelector("#cf-cost").value,
    }});
    statusNote.textContent = "Saved — takes effect within ~5 seconds.";
  });
  form.querySelector("#cf-rotate").addEventListener("click", async () => {
    if (!window.confirm("Generate a new backend API key? The old env key keeps working until you remove it.")) return;
    const r = await api("config/rotate-key", { method: "POST" });
    const note = el("div", "cc-note");
    note.appendChild(el("div", "", r.note));
    note.appendChild(el("div", "cc-key", r.new_key));
    cfg.appendChild(note);
  });

  const prompt = card("Generation prompt (versioned)");
  const active = prompts.versions.find((v) => v.active);
  prompt.appendChild(el("div", "cc-note", active
    ? `Active override: version ${active.id} (created ${fmtDate(active.created_ts)})`
    : "Using the built-in default prompt."));
  const textarea = el("textarea", "cc-textarea");
  textarea.value = active ? active.body : prompts.default;
  prompt.appendChild(textarea);
  const promptForm = el("div", "cc-form");
  promptForm.innerHTML = `
    <button id="pr-save" type="button">Save as new version + activate</button>
    <button id="pr-default" type="button">Revert to built-in default</button>
    <span id="pr-status" class="cc-note"></span>`;
  prompt.appendChild(promptForm);
  const versions = el("div");
  if (prompts.versions.length) {
    versions.appendChild(table(["Version", "Created", "Active", "Preview", "Actions"],
      prompts.versions.map((v) => {
        const actions = el("div", "cc-actions");
        const activate = el("button", "", "Activate");
        activate.addEventListener("click", async () => { await api(`prompts/${v.id}/activate`, { method: "POST" }); renderAdministration(); });
        actions.appendChild(activate);
        return [v.id, fmtDate(v.created_ts), v.active ? "✓" : "", el("span", "muted", v.body.slice(0, 80)), actions];
      })));
  }
  prompt.appendChild(versions);
  content.appendChild(prompt);

  promptForm.querySelector("#pr-save").addEventListener("click", async () => {
    await api("prompts", { method: "POST", body: { body: textarea.value, activate: true } });
    promptForm.querySelector("#pr-status").textContent = "Saved and activated.";
    renderAdministration();
  });
  promptForm.querySelector("#pr-default").addEventListener("click", async () => {
    await api("prompts/deactivate", { method: "POST" });
    renderAdministration();
  });

  const grid = el("div", "cc-grid cols-2");
  const emb = card("Embedding registry");
  emb.appendChild(table(["Field", "Value"], Object.entries(embedding).map(([k, v]) => [k, String(v)])));
  grid.appendChild(emb);

  const ops = card("Operations");
  const opsForm = el("div", "cc-form");
  opsForm.innerHTML = `
    <button id="op-backup" type="button">Download backup (no vectors)</button>
    <button id="op-backup-full" type="button">Backup incl. Chroma</button>
    <a class="cc-back" href="/users" style="align-self:center">User management →</a>`;
  ops.appendChild(opsForm);
  ops.appendChild(el("div", "cc-note", "Backups zip the processed papers, datasets, PDFs, ops + user databases. Restore = unzip into the data folder."));
  grid.appendChild(ops);
  content.appendChild(grid);

  opsForm.querySelector("#op-backup").addEventListener("click", () => { window.location = "/admin/api/backup"; });
  opsForm.querySelector("#op-backup-full").addEventListener("click", () => { window.location = "/admin/api/backup?include_chroma=true"; });
}

/* -------------------------------------------------------------- routing */

const RENDERERS = {
  overview: renderOverview, documents: renderDocuments, retrieval: renderRetrieval,
  generation: renderGeneration, evaluation: renderEvaluation, analytics: renderAnalytics,
  observability: renderObservability, administration: renderAdministration,
};

async function loadAlerts() {
  try {
    const data = await api("alerts");
    alertsBox.innerHTML = "";
    data.alerts.forEach((alert) => {
      alertsBox.appendChild(el("div", `cc-alert ${alert.severity}`, `⚠ ${alert.message}`));
    });
  } catch { /* alerts are best-effort */ }
}

async function render() {
  const section = (window.location.hash || "#overview").slice(1);
  currentSection = RENDERERS[section] ? section : "overview";
  title.textContent = SECTION_TITLES[currentSection];
  document.querySelectorAll("#cc-nav a").forEach((a) =>
    a.classList.toggle("active", a.dataset.section === currentSection));
  stopFeed();
  content.innerHTML = "";
  content.appendChild(el("div", "cc-empty", "Loading…"));
  try {
    await RENDERERS[currentSection]();
  } catch (error) {
    content.innerHTML = "";
    content.appendChild(el("div", "cc-empty", `Failed to load: ${error.message}. Is the backend reachable?`));
  }
}

window.addEventListener("hashchange", render);
rangeSelect.addEventListener("change", render);
refreshButton.addEventListener("click", () => { render(); loadAlerts(); });
liveButton.addEventListener("click", () => {
  live = !live;
  liveButton.classList.toggle("is-live", live);
  liveLabel.textContent = live ? "Live" : "Paused";
  if (currentSection === "overview") render();
});

render();
loadAlerts();
window.setInterval(loadAlerts, 60000);
