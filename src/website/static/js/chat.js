const messages = document.querySelector("#messages");
const chatForm = document.querySelector("#chat-form");
const questionInput = document.querySelector("#question");
const paperUpload = document.querySelector("#paper-upload");
const fileLabel = document.querySelector("#file-label");
const downloadExtra = document.querySelector("#download-extra");
const maxResults = document.querySelector("#max-results");
const citationStyle = document.querySelector("#citation-style");
const welcome = document.querySelector("#welcome");
const submitButton = document.querySelector("#submit-button");
const conversationList = document.querySelector("#conversation-list");
const newChatButton = document.querySelector("#new-chat");
let activeEvents = null;
let activeJobId = null;
let activeProcessView = null;
let activeStartController = null;
let isRunActive = false;
let activeConversationId = null;

function hideWelcome() {
  if (welcome) {
    welcome.classList.add("hidden");
  }
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

// Minimal markdown renderer operating on ALREADY-ESCAPED html (safe by
// construction: input comes from escapeHtml/linkifyCitations). Supports
// headings, bullet/numbered lists, paragraphs, **bold** and `code`.
function mdLite(html) {
  const out = [];
  let list = null;
  let para = [];
  const flushPara = () => {
    if (para.length) {
      out.push("<p>" + para.join(" ") + "</p>");
      para = [];
    }
  };
  const closeList = () => {
    if (list) {
      out.push("</" + list + ">");
      list = null;
    }
  };
  for (const raw of String(html).split("\n")) {
    const line = raw.trim();
    const heading = line.match(/^#{1,3}\s+(.*)$/);
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    const numbered = line.match(/^\d+[.)]\s+(.*)$/);
    if (!line) {
      flushPara();
      closeList();
    } else if (heading) {
      flushPara();
      closeList();
      out.push("<h4>" + heading[1] + "</h4>");
    } else if (bullet) {
      flushPara();
      if (list !== "ul") {
        closeList();
        out.push("<ul>");
        list = "ul";
      }
      out.push("<li>" + bullet[1] + "</li>");
    } else if (numbered) {
      flushPara();
      if (list !== "ol") {
        closeList();
        out.push("<ol>");
        list = "ol";
      }
      out.push("<li>" + numbered[1] + "</li>");
    } else {
      closeList();
      para.push(line);
    }
  }
  flushPara();
  closeList();
  return out
    .join("")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

// Transient notification instead of silent failures.
function showToast(message) {
  let container = document.querySelector(".toast-container");
  if (!container) {
    container = document.createElement("div");
    container.className = "toast-container";
    document.body.appendChild(container);
  }
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  container.appendChild(toast);
  window.setTimeout(() => {
    toast.classList.add("leaving");
    window.setTimeout(() => toast.remove(), 260);
  }, 4200);
}

// Normalise ranking scores into bar widths (18-100%). Prefers the
// cross-encoder rerank score; falls back to inverted bi-encoder distance.
function relevancePercents(sources) {
  const spread = (values, invert) => {
    const valid = values.filter((v) => v !== null && isFinite(v));
    if (valid.length < 2 || Math.max(...valid) === Math.min(...valid)) return null;
    const max = Math.max(...valid);
    const min = Math.min(...valid);
    return values.map((v) => {
      if (v === null || !isFinite(v)) return 55;
      const t = (v - min) / (max - min);
      return Math.round(18 + 82 * (invert ? 1 - t : t));
    });
  };
  const byRerank = spread(sources.map((s) => (typeof s.rerank_score === "number" ? s.rerank_score : null)), false);
  if (byRerank) return byRerank;
  const byDistance = spread(sources.map((s) => (typeof s.distance === "number" ? s.distance : null)), true);
  if (byDistance) return byDistance;
  return sources.map(() => 70);
}

// Compact source cards (number, title, meta, relevance bar) that expand to
// reveal the full reference and retrieved chunk.
function buildSources(article, sources) {
  const wrap = document.createElement("div");
  wrap.className = "sources";
  const label = document.createElement("div");
  label.className = "sources-label";
  label.textContent = "Sources";
  const grid = document.createElement("div");
  grid.className = "sources-grid";
  const percents = relevancePercents(sources);

  sources.forEach((source, index) => {
    const details = document.createElement("details");
    details.dataset.sourceIndex = source.index || index + 1;

    const summary = document.createElement("summary");
    const top = document.createElement("div");
    top.className = "src-top";
    const num = document.createElement("span");
    num.className = "src-num";
    num.textContent = source.index || index + 1;
    const title = document.createElement("span");
    title.className = "src-title";
    title.textContent = source.title || "Untitled";
    top.appendChild(num);
    top.appendChild(title);

    const metaLine = document.createElement("div");
    metaLine.className = "src-meta-line";
    const surname = leadSurname(source.authors);
    const multipleAuthors = String(source.authors || "").includes(";");
    metaLine.textContent = [
      surname ? surname + (multipleAuthors ? " et al." : "") : "",
      source.year || "",
      String(source.section || "").replace(/_/g, " "),
    ]
      .filter(Boolean)
      .join(" · ");

    const bar = document.createElement("div");
    bar.className = "src-bar";
    const fill = document.createElement("span");
    fill.className = "src-bar-fill";
    fill.style.width = `${percents[index]}%`;
    bar.appendChild(fill);

    summary.appendChild(top);
    summary.appendChild(metaLine);
    summary.appendChild(bar);

    const reference = document.createElement("div");
    reference.className = "source-meta";
    reference.textContent = source.reference || `${source.title || "Untitled"} ${source.year ? `(${source.year})` : ""}`;
    const chunk = document.createElement("p");
    chunk.textContent = source.chunk || "";

    details.appendChild(summary);
    details.appendChild(reference);
    details.appendChild(chunk);
    grid.appendChild(details);
  });

  wrap.appendChild(label);
  wrap.appendChild(grid);

  // Clicking an inline citation pill opens and highlights its source card.
  article.addEventListener("click", (event) => {
    const link = event.target.closest(".cite-link");
    if (!link) return;
    const targetIndex = link.getAttribute("data-source");
    const target = article.querySelector(`.sources details[data-source-index="${targetIndex}"]`);
    if (!target) return;
    target.open = true;
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    target.classList.add("source-flash");
    window.setTimeout(() => target.classList.remove("source-flash"), 1300);
  });

  return wrap;
}

function citeAnchor(index, rawText) {
  return `<a class="cite-link" data-source="${index}">${escapeHtml(rawText)}</a>`;
}

// The lead author's surname, used to resolve author-date citations by content.
function leadSurname(authors) {
  const first = String(authors || "").split(";")[0].trim();
  if (!first) return "";
  if (first.includes(",")) return first.split(",")[0].trim();
  const parts = first.split(/\s+/);
  return parts[parts.length - 1] || "";
}

// Turn the in-text citation markers an answer contains into clickable links
// pointing at the matching source. The clickable token is whatever the chosen
// style produced (e.g. "(Smith et al., 2023)", "(Doe)", "[1]", "(1)").
//
// Matching is heuristic so it also catches forms the model paraphrases:
// narrative ("Smith et al. (2023)"), punctuation drift ("(Smith and Jones
// 2023)"), and grouped numerics ("[1, 2]", "[1-3]"). Everything is escaped, so
// model output cannot inject HTML; an unrecognized form simply stays plain.
function linkifyCitations(text, sources) {
  const exactToIndex = new Map();
  const authorDate = [];
  const numericValid = new Set();

  sources.forEach((source) => {
    const marker = (source.citation || "").trim();
    const index = source.index || 0;
    if (!index) return;
    if (marker && !exactToIndex.has(marker)) {
      exactToIndex.set(marker, index);
    }
    if (/^[\[(]\d+[)\]]$/.test(marker)) {
      numericValid.add(index);
    } else {
      authorDate.push({ index, surname: leadSurname(source.authors).toLowerCase(), year: String(source.year || "") });
    }
  });

  // Resolve an author-date-looking span (e.g. "Smith et al. (2023)") to a source
  // by matching the lead surname, and the year when the span has one.
  function resolveAuthorDate(span) {
    const lower = span.toLowerCase();
    const yearMatch = span.match(/\b(?:n\.d\.|(?:18|19|20)\d{2})[a-z]?\b/);
    const year = yearMatch ? yearMatch[0].replace(/[a-z]$/, "") : "";
    let fallback = null;
    for (const candidate of authorDate) {
      if (!candidate.surname) continue;
      if (!new RegExp(`\\b${escapeRegExp(candidate.surname)}\\b`).test(lower)) continue;
      if (year && candidate.year) {
        if (candidate.year === year) return candidate.index; // strongest match
      } else if (fallback === null) {
        fallback = candidate.index;
      }
    }
    return fallback;
  }

  // Wrap each valid source number inside a "[1, 2]" / "[1-3]" group, leaving a
  // group with no valid index (e.g. a year like "(2023)") untouched.
  function renderNumericGroup(span) {
    let linked = false;
    const inner = span.slice(1, -1).replace(/\d+/g, (num) => {
      const idx = parseInt(num, 10);
      if (numericValid.has(idx)) {
        linked = true;
        return citeAnchor(idx, num);
      }
      return num;
    });
    return linked ? escapeHtml(span[0]) + inner + escapeHtml(span[span.length - 1]) : null;
  }

  const matchers = [];
  if (exactToIndex.size) {
    const union = Array.from(exactToIndex.keys()).sort((a, b) => b.length - a.length).map(escapeRegExp).join("|");
    matchers.push({ re: new RegExp(union, "g"), render: (m) => citeAnchor(exactToIndex.get(m[0]), m[0]) });
  }
  // Narrative author-date: "Smith et al. (2023)", "Doe and Roe (2021)".
  matchers.push({
    re: /[A-Z][A-Za-z'’.-]+(?:\s+(?:and|&)\s+[A-Z][A-Za-z'’.-]+)*(?:\s+et al\.?)?\s*\((?:n\.d\.|(?:18|19|20)\d{2}[a-z]?)\)/g,
    render: (m) => {
      const index = resolveAuthorDate(m[0]);
      return index ? citeAnchor(index, m[0]) : null;
    },
  });
  // Parenthetical author-date: "(Smith et al., 2023)", "(Doe)".
  matchers.push({
    re: /\([^()]{1,80}\)/g,
    render: (m) => {
      const index = resolveAuthorDate(m[0]);
      return index ? citeAnchor(index, m[0]) : null;
    },
  });
  // Numeric groups in brackets or parentheses.
  matchers.push({ re: /\[\s*\d[\d\s,;–-]*\]/g, render: renderNumericGroup });
  matchers.push({ re: /\(\s*\d[\d\s,;–-]*\)/g, render: renderNumericGroup });

  // Single left-to-right scan: at each position pick the earliest match (ties
  // broken by matcher priority), so we never wrap text already inside a link.
  let result = "";
  let pos = 0;
  while (pos < text.length) {
    let best = null;
    matchers.forEach((matcher, priority) => {
      matcher.re.lastIndex = pos;
      const match = matcher.re.exec(text);
      if (match && (!best || match.index < best.start || (match.index === best.start && priority < best.priority))) {
        best = { start: match.index, end: match.index + match[0].length, match, matcher, priority };
      }
    });
    if (!best) {
      result += escapeHtml(text.slice(pos));
      break;
    }
    result += escapeHtml(text.slice(pos, best.start));
    const rendered = best.matcher.render(best.match);
    result += rendered !== null ? rendered : escapeHtml(text.slice(best.start, best.end));
    pos = best.end;
  }
  return result;
}

function appendMessage(role, text, sources = [], meta = {}) {
  hideWelcome();
  const article = document.createElement("article");
  article.className = `message ${role}`;

  if (meta.needsClarification) {
    article.classList.add("clarify");
    const badge = document.createElement("span");
    badge.className = "clarify-badge";
    badge.textContent = "Needs clarification";
    article.appendChild(badge);
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (role === "assistant") {
    // Assistant replies render as a document card: header strip with brand +
    // run stats, markdown body, and the sources grid in one container.
    const card = document.createElement("div");
    card.className = "answer-card";

    const head = document.createElement("div");
    head.className = "answer-head";
    const spark = document.createElement("span");
    spark.className = "answer-spark";
    spark.textContent = "◆";
    const brand = document.createElement("span");
    brand.className = "answer-brand";
    brand.textContent = "Academic RAG";
    const stats = document.createElement("span");
    stats.className = "answer-stats";
    const paperCount = new Set(sources.map((source) => source.title || source.index)).size;
    const bits = [];
    if (sources.length) bits.push(`${paperCount} paper${paperCount === 1 ? "" : "s"}`);
    if (meta.stats && meta.stats.steps) bits.push(`${meta.stats.steps} steps`);
    if (meta.stats && meta.stats.seconds) bits.push(`${meta.stats.seconds}s`);
    stats.textContent = bits.join(" · ");
    head.appendChild(spark);
    head.appendChild(brand);
    head.appendChild(stats);
    card.appendChild(head);

    bubble.innerHTML = mdLite(sources.length > 0 ? linkifyCitations(text, sources) : escapeHtml(text));
    card.appendChild(bubble);

    if (sources.length > 0) {
      card.appendChild(buildSources(article, sources));
    }
    article.appendChild(card);

    const actions = document.createElement("div");
    actions.className = "message-actions";
    const copyButton = document.createElement("button");
    copyButton.type = "button";
    copyButton.className = "copy-button";
    copyButton.textContent = "Copy";
    copyButton.addEventListener("click", async () => {
      await copyText(text);
      copyButton.textContent = "✓ Copied";
      window.setTimeout(() => {
        copyButton.textContent = "Copy";
      }, 1200);
    });
    actions.appendChild(copyButton);

    // Feedback thumbs: aggregated in the Control Center's evaluation page.
    [["👍", 1], ["👎", -1]].forEach(([glyph, rating]) => {
      const thumb = document.createElement("button");
      thumb.type = "button";
      thumb.className = "copy-button feedback-button";
      thumb.textContent = glyph;
      thumb.addEventListener("click", async () => {
        try {
          await fetch("/api/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ rating, question: meta.question || "", conversation_id: activeConversationId }),
          });
          thumb.classList.add("feedback-sent");
          thumb.disabled = true;
        } catch (error) { /* non-critical */ }
      });
      actions.appendChild(thumb);
    });

    // Export controls (only meaningful when the answer has sources to cite).
    if (sources.length > 0) {
      const exportSelect = document.createElement("select");
      exportSelect.className = "export-select";
      [
        ["md", "Markdown"],
        ["docx", "Word"],
        ["html", "HTML"],
        ["bib", "BibTeX"],
      ].forEach(([value, optionLabel]) => {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = optionLabel;
        exportSelect.appendChild(option);
      });
      const exportButton = document.createElement("button");
      exportButton.type = "button";
      exportButton.className = "copy-button";
      exportButton.textContent = "Export";
      exportButton.addEventListener("click", () =>
        exportMessage(exportSelect.value, meta.question || "", text, sources, exportButton)
      );
      actions.appendChild(exportSelect);
      actions.appendChild(exportButton);
    }

    article.appendChild(actions);
  } else {
    bubble.textContent = text;
    article.appendChild(bubble);
  }

  messages.appendChild(article);
  messages.scrollTop = messages.scrollHeight;
  return article;
}

function appendProcessMessage() {
  hideWelcome();
  const article = document.createElement("article");
  article.className = "message assistant process-message";

  const details = document.createElement("details");
  details.className = "process-card";

  const summary = document.createElement("summary");
  summary.className = "process-summary";

  const title = document.createElement("span");
  title.className = "process-title";
  title.textContent = "";

  const dots = document.createElement("span");
  dots.className = "working-dots";
  dots.setAttribute("aria-hidden", "true");
  dots.innerHTML = "<span></span><span></span><span></span>";

  // Live progress bar (e.g. byte-level download progress for the current paper).
  // Hidden until a stage reports measurable progress.
  const progressWrap = document.createElement("div");
  progressWrap.className = "process-progress hidden";
  const progressLabel = document.createElement("div");
  progressLabel.className = "process-progress-label";
  const progressTrack = document.createElement("div");
  progressTrack.className = "process-progress-track";
  const progressBar = document.createElement("div");
  progressBar.className = "process-progress-bar";
  progressTrack.appendChild(progressBar);
  progressWrap.appendChild(progressLabel);
  progressWrap.appendChild(progressTrack);

  const list = document.createElement("ol");
  list.className = "process-list";

  summary.appendChild(dots);
  summary.appendChild(title);
  details.appendChild(summary);
  details.appendChild(progressWrap);
  details.appendChild(list);
  article.appendChild(details);
  messages.appendChild(article);
  messages.scrollTop = messages.scrollHeight;

  return { article, list, title, dots, details, progressWrap, progressLabel, progressBar };
}

// Update the inline progress bar for stages that report measurable progress
// (paper download bytes, extraction, embedding). Updating in place avoids
// flooding the step list with one row per byte-progress tick.
function updateProgress(processView, data) {
  if (!processView || !processView.progressWrap) return;
  const measurable = ["download", "extract", "embed"].includes(data.stage);
  const finished = ["complete", "failed", "cancelled", "missing"].includes(data.status);
  if (measurable && !finished) {
    const percent = typeof data.percent === "number" ? data.percent : 0;
    processView.progressWrap.classList.remove("hidden");
    processView.progressLabel.textContent = `${data.message || ""} — ${percent}%`;
    processView.progressBar.style.width = `${percent}%`;
  } else if (finished) {
    processView.progressWrap.classList.add("hidden");
  }
}

function addProcessStep(processView, data) {
  const item = document.createElement("li");
  item.className = data.status === "complete" ? "process-item complete" : "process-item";

  const dot = document.createElement("span");
  dot.className = "process-dot";

  const text = document.createElement("span");
  const stage = data.stage || data.status || "step";
  text.textContent = `${stage}: ${data.message || ""}`;

  item.appendChild(dot);
  item.appendChild(text);
  processView.list.appendChild(item);
  messages.scrollTop = messages.scrollHeight;
}

async function exportMessage(format, question, answer, sources, button) {
  const original = button.textContent;
  button.textContent = "…";
  try {
    const response = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format, question, answer, sources }),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      button.textContent = payload.error ? "Unavailable" : "Error";
      showToast(payload.error || "Export failed.");
      window.setTimeout(() => (button.textContent = original), 1800);
      return;
    }
    const blob = await response.blob();
    const disposition = response.headers.get("Content-Disposition") || "";
    const match = disposition.match(/filename="?([^"]+)"?/);
    const filename = match ? match[1] : `literature_review.${format}`;
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    button.textContent = "Saved";
    window.setTimeout(() => (button.textContent = original), 1200);
  } catch (error) {
    button.textContent = "Error";
    showToast("Export failed.");
    window.setTimeout(() => (button.textContent = original), 1800);
  }
}

async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  textarea.select();
  document.execCommand("copy");
  textarea.remove();
}

function formatQuestionSummary(question, file) {
  if (!file) {
    return question;
  }
  return `${question}\n\nAttached PDF: ${file.name}`;
}

async function loadConversations() {
  if (!conversationList) return;
  try {
    const response = await fetch("/api/conversations");
    const data = await response.json();
    renderConversations(data.conversations || []);
  } catch (error) {
    /* sidebar is non-critical; ignore transient failures */
  }
}

function renderConversations(items) {
  if (!conversationList) return;
  conversationList.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "conversation-empty";
    empty.textContent = "No saved chats yet.";
    conversationList.appendChild(empty);
    return;
  }
  items.forEach((conv) => {
    const item = document.createElement("div");
    item.className = "conversation-item" + (conv.id === activeConversationId ? " active" : "");

    const title = document.createElement("span");
    title.className = "title";
    title.textContent = conv.title || "Untitled chat";
    title.addEventListener("click", () => openConversation(conv.id));

    const del = document.createElement("button");
    del.className = "conversation-delete";
    del.type = "button";
    del.textContent = "✕";
    del.title = "Delete chat";
    del.addEventListener("click", async (event) => {
      event.stopPropagation();
      if (!window.confirm("Delete this chat? This cannot be undone.")) return;
      await fetch(`/api/conversations/${conv.id}`, { method: "DELETE" });
      if (conv.id === activeConversationId) {
        startNewChat();
      } else {
        loadConversations();
      }
    });

    item.appendChild(title);
    item.appendChild(del);
    conversationList.appendChild(item);
  });
}

async function openConversation(id) {
  try {
    const response = await fetch(`/api/conversations/${id}`);
    if (!response.ok) return;
    const data = await response.json();
    activeConversationId = id;
    messages.innerHTML = "";
    hideWelcome();
    let lastUserContent = "";
    (data.messages || []).forEach((message) => {
      if (message.role === "user") {
        lastUserContent = message.content;
        appendMessage("user", message.content);
      } else {
        appendMessage("assistant", message.content, message.sources || [], { question: lastUserContent });
      }
    });
    loadConversations();
  } catch (error) {
    /* ignore */
  }
}

function startNewChat() {
  activeConversationId = null;
  messages.innerHTML = "";
  if (welcome) {
    welcome.classList.remove("hidden");
  }
  loadConversations();
}

async function ensureConversation(question) {
  if (activeConversationId) return activeConversationId;
  try {
    const response = await fetch("/api/conversations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: question.slice(0, 48) }),
    });
    const data = await response.json();
    activeConversationId = data.id || null;
    loadConversations();
  } catch (error) {
    activeConversationId = null;
  }
  return activeConversationId;
}

// Assistant messages are persisted server-side by the Flask SSE proxy when the
// job completes, so the browser only refreshes the sidebar here.

if (newChatButton) {
  newChatButton.addEventListener("click", startNewChat);
}

loadConversations();

// Empty-state suggestion chips: clicking one fills the composer so a first-time
// (or demo) user always has somewhere to start.
const SUGGESTIONS = [
  "What is hybrid retrieval?",
  "How does cross-encoder reranking improve RAG?",
  "What is dense passage retrieval?",
  "How does RA-DIT differ from standard RAG?",
];
const suggestionBox = document.querySelector("#suggestions");
if (suggestionBox) {
  SUGGESTIONS.forEach((questionText) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "suggestion-chip";
    chip.textContent = questionText;
    chip.addEventListener("click", () => {
      questionInput.value = questionText;
      questionInput.focus();
    });
    suggestionBox.appendChild(chip);
  });
}

// Rotating placeholder examples while the composer is idle.
const PLACEHOLDERS = [
  "Ask about a research topic...",
  "Try: what is dense passage retrieval?",
  "Try: compare sparse and dense retrieval",
  "Try: what were the results of this paper?",
];
let placeholderIndex = 0;
window.setInterval(() => {
  if (!questionInput || questionInput.value || document.activeElement === questionInput) return;
  placeholderIndex = (placeholderIndex + 1) % PLACEHOLDERS.length;
  questionInput.placeholder = PLACEHOLDERS[placeholderIndex];
}, 4000);

if (paperUpload) {
  paperUpload.addEventListener("change", () => {
    const file = paperUpload.files && paperUpload.files[0];
    fileLabel.textContent = file ? file.name : "Attach PDF";
  });
}

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

function setComposerRunning(isRunning) {
  isRunActive = isRunning;
  if (!submitButton) return;
  submitButton.classList.toggle("is-stopping", isRunning);
  submitButton.type = isRunning ? "button" : "submit";
  submitButton.setAttribute("aria-label", isRunning ? "Stop response" : "Send message");
}

if (submitButton) {
  submitButton.addEventListener("click", async (event) => {
    if (!isRunActive) return;
    event.preventDefault();
    await stopActiveResearch(activeProcessView);
  });
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (isRunActive) {
    await stopActiveResearch(activeProcessView);
    return;
  }

  const question = questionInput.value.trim();
  if (!question) return;

  const selectedFile = paperUpload.files && paperUpload.files[0] ? paperUpload.files[0] : null;
  appendMessage("user", formatQuestionSummary(question, selectedFile));
  questionInput.value = "";

  const startedAt = Date.now();
  const processView = appendProcessMessage();
  activeProcessView = processView;
  setComposerRunning(true);
  activeStartController = new AbortController();
  addProcessStep(processView, { stage: "queued", message: "Preparing request" });

  // Make sure this turn belongs to a saved conversation so it can be recalled.
  const conversationId = await ensureConversation(question);

  const formData = new FormData();
  formData.append("question", question);
  formData.append("download_extra", downloadExtra.checked ? "true" : "false");
  formData.append("max_results", maxResults.value || "3");
  formData.append("citation_style", citationStyle ? citationStyle.value : "apa");
  if (conversationId) {
    formData.append("conversation_id", conversationId);
  }
  if (selectedFile) {
    formData.append("paper", selectedFile);
  }

  try {
    const response = await fetch("/api/research", {
      method: "POST",
      body: formData,
      signal: activeStartController.signal,
    });
    activeStartController = null;
    const data = await response.json();
    if (!data.job_id) {
      throw new Error(data.error || "No job id returned.");
    }
    activeJobId = data.job_id;
    watchResearchProgress(data.job_id, processView, question, startedAt);
  } catch (error) {
    activeStartController = null;
    if (error.name === "AbortError") {
      addProcessStep(processView, { stage: "cancelled", message: "Stopped before processing started" });
    } else {
      addProcessStep(processView, { stage: "failed", message: String(error) });
      showToast("Couldn't start the research job. Check that the backend is reachable.");
    }
    processView.dots.classList.add("finished");
    setComposerRunning(false);
    activeProcessView = null;
  }
});

function watchResearchProgress(jobId, processView, question, startedAt) {
  const events = new EventSource(`/api/research/progress/${jobId}`);
  activeEvents = events;
  let lastMessage = "";
  let streamArticle = null;

  events.onmessage = (event) => {
    const data = JSON.parse(event.data);
    // Update the live progress bar on every tick (byte-level download percent,
    // etc.), but only append a new step when the textual stage/message changes
    // so byte-progress ticks don't flood the step list.
    updateProgress(processView, data);
    const messageKey = `${data.stage}|${data.message}|${data.status}`;
    if (messageKey !== lastMessage) {
      addProcessStep(processView, data);
      lastMessage = messageKey;
    }

    // Live token streaming: show the answer growing in a preview bubble. It is
    // plain text while streaming; the final message (with linked citations and
    // sources) replaces it on completion.
    if (data.answer_partial && data.status !== "complete") {
      if (!streamArticle) {
        streamArticle = document.createElement("article");
        streamArticle.className = "message assistant streaming";
        const streamBubble = document.createElement("div");
        streamBubble.className = "bubble";
        streamArticle.appendChild(streamBubble);
        messages.appendChild(streamArticle);
      }
      streamArticle.querySelector(".bubble").textContent = data.answer_partial;
      messages.scrollTop = messages.scrollHeight;
    }

    if (data.status === "complete") {
      if (streamArticle) {
        streamArticle.remove();
        streamArticle = null;
      }
      events.close();
      activeEvents = null;
      activeJobId = null;
      activeStartController = null;
      processView.dots.classList.add("finished");
      setComposerRunning(false);
      activeProcessView = null;
      const answerPayload = data.result && data.result.answer ? data.result.answer : {};
      const answerText = answerPayload.answer || "Answer ready, but no response text was returned.";
      const answerSources = answerPayload.sources || [];
      appendMessage("assistant", answerText, answerSources, {
        needsClarification: answerPayload.needs_clarification === true,
        question: question,
        stats: {
          steps: processView.list.children.length,
          seconds: startedAt ? ((Date.now() - startedAt) / 1000).toFixed(1) : null,
        },
      });
      loadConversations();
      if (paperUpload) {
        paperUpload.value = "";
        fileLabel.textContent = "Attach PDF";
      }
    }

    if (data.status === "failed" || data.status === "missing" || data.status === "cancelled") {
      if (streamArticle) {
        streamArticle.remove();
        streamArticle = null;
      }
      if (data.status === "failed") {
        showToast(data.message ? `Request failed: ${data.message}` : "The request failed.");
      }
      events.close();
      activeEvents = null;
      activeJobId = null;
      activeStartController = null;
      processView.dots.classList.add("finished");
      setComposerRunning(false);
      activeProcessView = null;
    }
  };

  events.onerror = () => {
    if (streamArticle) {
      streamArticle.remove();
      streamArticle = null;
    }
    addProcessStep(processView, { stage: "connection", message: "Progress connection closed" });
    showToast("Lost the progress connection. Check the backend and try again.");
    events.close();
    activeEvents = null;
    activeJobId = null;
    activeStartController = null;
    processView.dots.classList.add("finished");
    setComposerRunning(false);
    activeProcessView = null;
  };
}

async function stopActiveResearch(processView) {
  if (activeStartController) {
    activeStartController.abort();
    activeStartController = null;
  }
  if (activeEvents) {
    activeEvents.close();
    activeEvents = null;
  }
  if (activeJobId) {
    await fetch(`/api/research/cancel/${activeJobId}`, { method: "POST" });
    activeJobId = null;
  }
  if (processView) {
    processView.dots.classList.add("finished");
    addProcessStep(processView, { stage: "cancelled", message: "Stopped so you can edit your question" });
  }
  setComposerRunning(false);
  activeProcessView = null;
}
