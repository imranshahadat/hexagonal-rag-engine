const state = {
  chatThreadId: crypto.randomUUID(),
  chatHistory: [],
  ghThreadId: crypto.randomUUID(),
  selectedFile: null,
  config: null,
};

// ---- Helpers ----------------------------------------------------------------

const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "className") node.className = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  for (const child of children) {
    if (child === null || child === undefined) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function formatBytes(bytes) {
  const units = ["B", "KB", "MB", "GB"];
  let size = Number(bytes) || 0;
  let idx = 0;
  while (size >= 1024 && idx < units.length - 1) {
    size /= 1024;
    idx += 1;
  }
  return idx === 0 ? `${Math.round(size)} B` : `${size.toFixed(1)} ${units[idx]}`;
}

async function apiJson(path, options = {}) {
  const res = await fetch(path, options);
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const msg = data.detail || data.error || `HTTP ${res.status}`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

function buildFilterPayload() {
  const field = $("#filter-field").value.trim();
  const op = $("#filter-op").value;
  const raw = $("#filter-value").value.trim();
  if (!field || !raw) return null;

  if (op === "in") {
    const values = raw.split(",").map((v) => v.trim()).filter(Boolean);
    return values.length ? { [field]: { op: "in", value: values } } : null;
  }
  let value = raw;
  if (/^-?\d+$/.test(raw)) value = Number.parseInt(raw, 10);
  else if (/^-?\d+\.\d+$/.test(raw)) value = Number.parseFloat(raw);
  return { [field]: { op, value } };
}

function updateThreadChips() {
  $("#chat-thread-chip").textContent = `thread: ${state.chatThreadId.slice(0, 8)}`;
  $("#gh-thread-chip").textContent = `thread: ${state.ghThreadId.slice(0, 8)}`;
}

// ---- Navigation & Theme -----------------------------------------------------

document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.view;
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${target}`));
    if (target === "documents") loadDocuments();
    if (target === "system") loadSystemView();
  });
});

$("#theme-toggle").addEventListener("click", () => {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
});

// ---- Feedback Helper --------------------------------------------------------

function createFeedbackControls(runId) {
  const wrap = el("div", { className: "feedback-group" });
  if (!runId) return wrap;

  const send = async (btn, score, value) => {
    btn.disabled = true;
    try {
      const res = await apiJson("/api/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId, score, value, key: "user_feedback" }),
      });
      btn.classList.add("sent");
      btn.textContent = res.recorded ? `${value === "up" ? "👍" : "👎"} sent` : "traced off";
    } catch {
      btn.textContent = "failed";
    }
  };

  const upBtn = el("button", { className: "fb-btn", type: "button", title: "Thumbs up in LangSmith" }, "👍");
  const downBtn = el("button", { className: "fb-btn", type: "button", title: "Thumbs down in LangSmith" }, "👎");
  upBtn.addEventListener("click", () => send(upBtn, 1.0, "up"));
  downBtn.addEventListener("click", () => send(downBtn, 0.0, "down"));
  wrap.append(upBtn, downBtn);
  return wrap;
}

// ---- RAG Chat ---------------------------------------------------------------

function clearEmptyState(feed) {
  const empty = feed.querySelector(".empty-state");
  if (empty) empty.remove();
}

function appendUserMessage(feed, text) {
  clearEmptyState(feed);
  const card = el(
    "div",
    { className: "msg user" },
    el("div", { className: "msg-role" }, "You"),
    el("div", { className: "msg-body" }, text),
  );
  feed.append(card);
  feed.scrollTop = feed.scrollHeight;
}

function renderSourcesPanel(sources) {
  if (!sources || !sources.length) return null;
  const details = el(
    "details",
    { className: "panel" },
    el("summary", {}, `Retrieved Sources (${sources.length})`),
  );
  for (const s of sources) {
    const label = `[${s.index}] ${s.source}${s.page !== null && s.page !== undefined ? ` p.${s.page}` : ""}${s.kind ? ` · ${s.kind}` : ""}`;
    details.append(
      el(
        "div",
        { className: "source-item" },
        el(
          "div",
          { className: "source-head" },
          el("span", {}, label),
          el("span", { className: "pill" }, `score ${Number(s.score).toFixed(3)}`),
        ),
        el("div", { className: "source-text" }, s.text),
      ),
    );
  }
  return details;
}

function renderAssistantMessage(feed, { answer, sources, stats, latency_ms, run_id, cache_hit, withheld_chunks }) {
  clearEmptyState(feed);
  const body = el("div", { className: "msg-body" }, answer);
  const meta = el("div", { className: "msg-meta" });

  if (latency_ms !== undefined) meta.append(el("span", { className: "pill" }, `${latency_ms} ms`));
  if (cache_hit) meta.append(el("span", { className: "pill ok" }, "cache HIT"));
  if (withheld_chunks > 0) meta.append(el("span", { className: "pill warn" }, `guard: ${withheld_chunks} withheld`));
  for (const st of stats || []) meta.append(el("span", { className: "pill" }, st));
  if (run_id) meta.append(el("span", { className: "pill" }, `run:${run_id.slice(0, 8)}`));
  meta.append(createFeedbackControls(run_id));

  const card = el(
    "div",
    { className: "msg assistant" },
    el("div", { className: "msg-role" }, "Assistant"),
    body,
    renderSourcesPanel(sources),
    meta,
  );
  feed.append(card);
  feed.scrollTop = feed.scrollHeight;
  return { card, body, meta };
}

function appendErrorMessage(feed, errText) {
  clearEmptyState(feed);
  feed.append(
    el(
      "div",
      { className: "msg assistant error" },
      el("div", { className: "msg-role" }, "Pipeline Error"),
      el("div", { className: "msg-body" }, errText),
    ),
  );
  feed.scrollTop = feed.scrollHeight;
}

async function runStreamingChat(payload) {
  const feed = $("#chat-feed");
  const bodyEl = el("div", { className: "msg-body" }, "…");
  const sourcesSlot = el("div");
  const metaEl = el("div", { className: "msg-meta" });
  const card = el(
    "div",
    { className: "msg assistant" },
    el("div", { className: "msg-role" }, "Assistant (Streaming)"),
    bodyEl,
    sourcesSlot,
    metaEl,
  );
  feed.append(card);
  feed.scrollTop = feed.scrollHeight;

  const res = await fetch("/api/v1/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok || !res.body) {
    const errText = await res.text();
    card.remove();
    throw new Error(errText || `HTTP ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let fullText = "";
  let metaInfo = {};

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";

    for (const frame of frames) {
      let eventName = "message";
      let dataStr = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      const data = JSON.parse(dataStr);
      if (eventName === "metadata") {
        metaInfo = data;
        bodyEl.textContent = "";
        const panel = renderSourcesPanel(data.sources);
        if (panel) sourcesSlot.replaceChildren(panel);
      } else if (eventName === "token") {
        fullText += data.text || "";
        bodyEl.textContent = fullText;
        feed.scrollTop = feed.scrollHeight;
      } else if (eventName === "done") {
        metaEl.replaceChildren();
        if (data.latency_ms !== undefined) metaEl.append(el("span", { className: "pill" }, `${data.latency_ms} ms`));
        if (metaInfo.cache_hit) metaEl.append(el("span", { className: "pill ok" }, "cache HIT"));
        for (const st of data.stats || []) metaEl.append(el("span", { className: "pill" }, st));
        if (data.run_id) metaEl.append(el("span", { className: "pill" }, `run:${data.run_id.slice(0, 8)}`));
        metaEl.append(createFeedbackControls(data.run_id));
      }
    }
  }
  return fullText;
}

$("#chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = $("#chat-input");
  const question = input.value.trim();
  if (!question) return;

  const sendBtn = $("#chat-send-btn");
  sendBtn.disabled = true;
  input.value = "";

  const feed = $("#chat-feed");
  appendUserMessage(feed, question);

  const payload = {
    question,
    thread_id: state.chatThreadId,
    history: state.chatHistory.slice(-8),
    filter: buildFilterPayload(),
    top_k: Math.max(1, Math.min(20, Number.parseInt($("#opt-topk").value, 10) || 4)),
    use_cache: $("#opt-cache").checked,
    use_reranker: $("#opt-rerank").checked,
  };

  try {
    let answerText = "";
    if ($("#opt-stream").checked) {
      answerText = await runStreamingChat(payload);
    } else {
      const data = await apiJson("/api/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      answerText = data.answer;
      renderAssistantMessage(feed, data);
    }
    state.chatHistory.push({ role: "user", content: question }, { role: "assistant", content: answerText });
  } catch (err) {
    appendErrorMessage(feed, err.message);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
});

$("#chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("#chat-form").requestSubmit();
  }
});

$("#new-thread-btn").addEventListener("click", () => {
  state.chatThreadId = crypto.randomUUID();
  state.chatHistory = [];
  updateThreadChips();
  $("#chat-feed").replaceChildren(
    el(
      "div",
      { className: "empty-state" },
      el("div", { className: "empty-icon" }, "◈"),
      el("h3", {}, "New conversation thread started"),
      el("p", {}, `LangSmith thread_id: ${state.chatThreadId}`),
    ),
  );
});

// ---- Documents & Ingestion --------------------------------------------------

function showIngestBanner(ok, message) {
  const banner = $("#ingest-status-banner");
  banner.className = `banner ${ok ? "ok" : "err"}`;
  banner.textContent = message;
}

async function loadDocuments() {
  const tbody = $("#docs-tbody");
  try {
    const data = await apiJson("/api/v1/documents");
    $("#supported-types-hint").textContent = `Supported: ${data.supported_types.join(", ")}`;
    $("#docs-summary").textContent = `${data.files.length} file(s) · ${formatBytes(data.total_bytes)}`;
    tbody.replaceChildren();
    if (!data.files.length) {
      tbody.append(el("tr", {}, el("td", { colspan: 4, className: "muted" }, "No documents staged yet.")));
      return;
    }
    for (const f of data.files) {
      tbody.append(
        el(
          "tr",
          {},
          el("td", {}, f.filename),
          el("td", {}, el("span", { className: "pill" }, f.file_type)),
          el("td", {}, formatBytes(f.size_bytes)),
          el("td", {}, el("span", { className: `pill ${f.supported ? "ok" : "warn"}` }, f.supported ? "ready" : "unsupported")),
        ),
      );
    }
  } catch (err) {
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: 4, className: "muted" }, err.message)));
  }
}

const dropzone = $("#dropzone");
const fileInput = $("#file-input");

function selectFile(file) {
  state.selectedFile = file || null;
  $("#selected-file-label").textContent = file ? `${file.name} (${formatBytes(file.size)})` : "No file selected";
  $("#upload-submit-btn").disabled = !file;
}

$("#browse-file-btn").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
});

$("#upload-submit-btn").addEventListener("click", async () => {
  if (!state.selectedFile) return;
  const btn = $("#upload-submit-btn");
  btn.disabled = true;
  btn.textContent = "Ingesting…";
  try {
    const form = new FormData();
    form.append("file", state.selectedFile);
    form.append("index", String($("#upload-index-opt").checked));
    const res = await apiJson("/api/v1/documents/upload", { method: "POST", body: form });
    showIngestBanner(
      true,
      `Ingested ${res.files.map((f) => f.filename).join(", ")}: ${res.document_count} doc(s), ${res.chunk_count} chunk(s), indexed=${res.indexed} (${res.latency_ms} ms).`,
    );
    selectFile(null);
    fileInput.value = "";
    await loadDocuments();
  } catch (err) {
    showIngestBanner(false, `Upload failed: ${err.message}`);
  } finally {
    btn.textContent = "Upload & Ingest";
    btn.disabled = !state.selectedFile;
  }
});

$("#url-ingest-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("#url-submit-btn");
  const url = $("#ingest-url-input").value.trim();
  if (!url) return;
  btn.disabled = true;
  btn.textContent = "Fetching…";
  try {
    const res = await apiJson("/api/v1/documents/ingest-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, index: $("#url-index-opt").checked }),
    });
    showIngestBanner(
      true,
      `Ingested URL (${res.files.map((f) => f.filename).join(", ")}): ${res.document_count} doc(s), ${res.chunk_count} chunk(s), indexed=${res.indexed} (${res.latency_ms} ms).`,
    );
    $("#ingest-url-input").value = "";
    await loadDocuments();
  } catch (err) {
    showIngestBanner(false, `URL ingest failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Fetch & Ingest";
  }
});

$("#refresh-docs-btn").addEventListener("click", loadDocuments);

// ---- GitHub MCP Agent -------------------------------------------------------

$("#gh-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = $("#gh-input");
  const prompt = input.value.trim();
  if (!prompt) return;

  const btn = $("#gh-send-btn");
  btn.disabled = true;
  input.value = "";

  const feed = $("#gh-feed");
  appendUserMessage(feed, prompt);

  try {
    const data = await apiJson("/api/v1/github/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, thread_id: state.ghThreadId }),
    });

    const auditDetails = el(
      "details",
      { className: "panel" },
      el("summary", {}, `Security Audit Trail (${data.audit.length} events)`),
      el("ul", { className: "audit-list" }, ...data.audit.map((line) => el("li", {}, line))),
    );
    const meta = el(
      "div",
      { className: "msg-meta" },
      el("span", { className: "pill" }, `${data.latency_ms} ms`),
      el("span", { className: "pill" }, `tokens in:${data.input_tokens} out:${data.output_tokens}`),
      data.run_id ? el("span", { className: "pill" }, `run:${data.run_id.slice(0, 8)}`) : null,
      createFeedbackControls(data.run_id),
    );
    feed.append(
      el(
        "div",
        { className: "msg assistant" },
        el("div", { className: "msg-role" }, "GitHub MCP Agent"),
        el("div", { className: "msg-body" }, data.text),
        auditDetails,
        meta,
      ),
    );
    feed.scrollTop = feed.scrollHeight;
  } catch (err) {
    appendErrorMessage(feed, err.message);
  } finally {
    btn.disabled = false;
    input.focus();
  }
});

$("#gh-new-thread-btn").addEventListener("click", () => {
  state.ghThreadId = crypto.randomUUID();
  updateThreadChips();
  $("#gh-feed").replaceChildren(
    el(
      "div",
      { className: "empty-state" },
      el("div", { className: "empty-icon" }, "⌘"),
      el("h3", {}, "New GitHub MCP thread"),
      el("p", {}, `thread_id: ${state.ghThreadId}`),
    ),
  );
});

// ---- System Health, Config & Evals ------------------------------------------

async function loadSystemView() {
  const healthGrid = $("#health-grid");
  healthGrid.replaceChildren(el("div", { className: "card" }, "Running health checks…"));

  try {
    const [health, cfg, evals] = await Promise.all([
      apiJson("/api/v1/health"),
      apiJson("/api/v1/config"),
      apiJson("/api/v1/evaluations/history"),
    ]);

    healthGrid.replaceChildren();
    for (const [name, status] of Object.entries(health.components)) {
      const cls = status.startsWith("ok") ? "ok" : status === "disabled" ? "warn" : "err";
      healthGrid.append(
        el(
          "div",
          { className: "card" },
          el("div", { className: "health-card-title" }, name),
          el("div", { className: `pill ${cls} health-card-val` }, status),
        ),
      );
    }

    const kv = $("#config-kv");
    kv.replaceChildren();
    for (const [k, v] of Object.entries(cfg)) {
      kv.append(
        el("dt", {}, k),
        el("dd", {}, Array.isArray(v) ? v.join(", ") || "(none)" : String(v)),
      );
    }

    $("#evals-count").textContent = `${evals.total_runs} run(s)`;
    const tbody = $("#evals-tbody");
    tbody.replaceChildren();
    if (!evals.runs.length) {
      tbody.append(el("tr", {}, el("td", { colspan: 5, className: "muted" }, "No evaluation history yet.")));
    } else {
      for (const run of evals.runs.slice(0, 20)) {
        tbody.append(
          el(
            "tr",
            {},
            el("td", {}, String(run.run_id || "—")),
            el("td", {}, String(run.mode || "—")),
            el("td", {}, String(run.total_cases ?? "—")),
            el("td", {}, String(run.judge_model || "offline")),
            el("td", {}, run.duration_seconds !== undefined ? `${Number(run.duration_seconds).toFixed(1)}s` : "—"),
          ),
        );
      }
    }
  } catch (err) {
    healthGrid.replaceChildren(el("div", { className: "card" }, `Health check failed: ${err.message}`));
  }
}

$("#refresh-system-btn").addEventListener("click", loadSystemView);

// ---- Bootstrap --------------------------------------------------------------

async function bootstrap() {
  updateThreadChips();
  try {
    const cfg = await apiJson("/api/v1/config");
    state.config = cfg;
    $("#sidebar-env").textContent = `${cfg.app_env} · v${cfg.app_version} · ${cfg.llm_provider}`;
    $("#opt-topk").value = String(cfg.rerank_top_k || 4);
    $("#opt-cache").checked = Boolean(cfg.cache_enabled);

    const lsPill = $("#langsmith-pill");
    lsPill.replaceChildren(
      el("span", { className: `dot ${cfg.langsmith_enabled ? "ok" : "warn"}` }),
      el("span", {}, cfg.langsmith_enabled ? `LangSmith: ${cfg.langsmith_project}` : "LangSmith: off"),
    );

    // Populate metadata filter fields dynamically from AppSettings allowlist.
    const filterSel = $("#filter-field");
    filterSel.replaceChildren(el("option", { value: "" }, "No filter"));
    for (const f of cfg.allowed_metadata_filter_fields || []) {
      filterSel.append(el("option", { value: f }, f));
    }
  } catch {
    $("#sidebar-env").textContent = "API offline";
  }
}

bootstrap();
