// FinSage × Genie Agent mode — streaming client, trace renderer, paragraph viewer.
//
// Loaded after finsage.js and reuses its helpers (escapeHtml, wrapInlineNumbers, modal refs,
// getCurrentThread, renderThread). An assistant message produced by Genie looks like:
//   { role: "assistant", genie: true, streaming, plan: [str], steps: [step], answer: str,
//     elapsed_s, error }
// where each step is the object emitted by genie_backend (call_id, title, sql, kind, asset,
// columns, rows, paragraphs, source_filings, ...).

const GX = {
  paras: {},            // chunk_id -> paragraph lineage record
  quotes: {},           // exid -> [{ quote, chunk_id }]
  openSql: new Set(),   // call_ids whose SQL panel is expanded
  collapsed: new Set(), // exids whose trace panel is collapsed
};

const GX_KIND_LABEL = {
  metric_view: "Metric view",
  filing_search: "UC function",
  registry: "View",
  directory: "Table",
  sql: "SQL",
};

// ────── Streaming ──────
async function dispatchGenie(cur, text, requestSeq) {
  const msg = { role: "assistant", genie: true, streaming: true, plan: [], steps: [], answer: "",
                citations: [], t0: Date.now() };
  cur.messages.push(msg);
  renderThread();

  const apply = (ev) => {
    if (cur.requestSeq !== requestSeq) return;
    switch (ev.type) {
      case "conversation": cur.conversationId = ev.conversation_id; break;
      case "plan": msg.plan.push(ev.text); break;
      case "step": msg.steps.push(ev.step); break;
      case "step_done": {
        const i = msg.steps.findIndex(s => s.call_id === ev.step.call_id);
        if (i >= 0) msg.steps[i] = ev.step; else msg.steps.push(ev.step);
        (ev.step.paragraphs || []).forEach(p => { GX.paras[p.chunk_id] = p; });
        break;
      }
      case "answer": msg.answer = ev.text; break;
      case "done":
        msg.streaming = false;
        msg.elapsed_s = ev.elapsed_s;
        if (ev.conversation_id) cur.conversationId = ev.conversation_id;
        break;
      case "error":
        msg.streaming = false;
        msg.error = ev.message;
        if (ev.conversation_id) cur.conversationId = ev.conversation_id;
        break;
    }
    renderThread();
  };

  try {
    const res = await fetch("/api/genie/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, conversation_id: cur.conversationId || null }),
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let sep;
      while ((sep = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, sep);
        buf = buf.slice(sep + 2);
        const data = frame.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).trim()).join("");
        if (!data) continue;
        try { apply(JSON.parse(data)); } catch (e) { console.warn("Bad Genie event", e, data); }
      }
    }
  } catch (err) {
    if (cur.requestSeq === requestSeq) msg.error = `Genie request failed: ${err.message || err}`;
  } finally {
    if (cur.requestSeq === requestSeq) {
      msg.streaming = false;
      cur.inflight = false;
    }
    renderSidebar();
    renderThread();
  }
}

// ────── Formatting ──────
function gxFmtCell(col, val) {
  if (val === null || val === undefined || val === "") return "—";
  const c = String(col || "").toLowerCase();
  const n = Number(val);
  if (Number.isNaN(n)) return String(val);
  if (/(^|_)(fiscal_year|fiscal_quarter|rank|chunk_index|year|quarter)$/.test(c)) return String(Math.trunc(n));
  if (/_pct$|margin|growth|intensity|yoy|(^|_)gm$|(^|_)om$|(^|_)nm$/.test(c)) return `${n.toFixed(2)}%`;
  if (/debt_to_equity|ratio/.test(c)) return `${n.toFixed(2)}x`;
  if (c === "relevance" || c === "score") return n.toFixed(3);
  if (Math.abs(n) >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
  if (Math.abs(n) >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
  return n.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

function gxNorm(s) {
  return String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
}

// Locate `needle` inside `hay` ignoring everything but letters/digits; returns [start, end) in hay.
function gxLocate(hay, needle) {
  const map = [];
  let norm = "";
  for (let i = 0; i < hay.length; i++) {
    const ch = hay[i].toLowerCase();
    if (/[a-z0-9]/.test(ch)) { norm += ch; map.push(i); }
  }
  const n = gxNorm(needle);
  if (!n) return null;
  const tryFind = (frag) => {
    const k = norm.indexOf(frag);
    return k >= 0 ? k : -1;
  };
  let k = tryFind(n);
  if (k >= 0) return [map[k], map[k + n.length - 1] + 1];
  if (n.length > 300) {
    const head = tryFind(n.slice(0, 150));
    const tail = norm.indexOf(n.slice(-150), head >= 0 ? head : 0);
    if (head >= 0 && tail >= 0) return [map[head], map[tail + 149] + 1];
    if (head >= 0) return [map[head], map[Math.min(head + n.length - 1, map.length - 1)] + 1];
  }
  return null;
}

function gxUnescape(s) {
  return String(s || "").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">").replace(/&amp;/g, "&");
}

// Longest contiguous fragment of a quote that Genie may have trimmed with ellipses.
function gxQuoteCore(q) {
  return String(q || "").split(/\.\.\.|…|\[\.\.\.\]/).map(x => x.trim()).sort((a, b) => b.length - a.length)[0] || "";
}

function gxEngineTag(p) {
  if (p.retrieval_engine === "vector_search") return `<span class="gx-engine vs" title="Retrieved by the Vector Search hybrid index">Vector Search</span>`;
  if (p.retrieval_engine === "exact_fallback") return `<span class="gx-engine ex" title="Index returned too few rows in scope; exact embedding ranking filled the rest">exact fallback</span>`;
  if (p.retrieval_engine === "exact") return `<span class="gx-engine ex" title="Exact embedding ranking within the requested company, year and section">semantic · exact</span>`;
  return p.relevance != null ? p.relevance.toFixed(3) : "";
}

function gxLabel(p) {
  const bits = [p.ticker, `FY${p.fiscal_year}`];
  bits.push(p.filing_type === "10-Q" && p.fiscal_quarter ? `10-Q Q${p.fiscal_quarter}` : p.filing_type);
  bits.push(p.section_name);
  return bits.filter(Boolean).join(" · ");
}

// ────── Answer markdown ──────
function gxInline(s, ctx) {
  // s is already HTML-escaped.
  s = s.replace(/\s?@@stmt:([0-9a-f-]{36})@@\s?/g, (m, id) => {
    const step = ctx.steps.find(st => st.statement_id === id);
    if (!step) return " ";
    const n = ctx.steps.indexOf(step) + 1;
    return ` <span class="gx-ref" data-gx-call="${escapeHtml(step.call_id)}" data-exid="${ctx.exid}" title="Step ${n}: ${escapeHtml(step.title)}">${n}</span> `;
  });
  s = s.replace(/\\\[\[(\d+)\]\(([^)\s]+)\)\\\]|\[\[(\d+)\]\(([^)\s]+)\)\]/g, (m, n1, u1, n2, u2) => {
    const n = n1 || n2, url = (u1 || u2).replace(/&amp;/g, "&");
    const focus = (url.match(/gra_focus=([^&]+)/) || [])[1] || "";
    const step = ctx.steps.find(st => st.call_id === focus);
    const title = step ? escapeHtml(step.title) : "Genie step";
    const label = step ? ctx.steps.indexOf(step) + 1 : n;
    return `<span class="gx-ref" data-gx-call="${escapeHtml(focus)}" data-exid="${ctx.exid}" title="Step ${label}: ${title}">${label}</span>`;
  });
  s = s.replace(/\[([^\]\n]+?)\]\((https?:\/\/[^)\s]+)\)/g, (m, txt, url) =>
    `<a class="gx-link" href="${url}" target="_blank" rel="noopener">${txt}</a>`);
  s = s.replace(/(^|[\s(])(https:\/\/www\.sec\.gov\/[^\s)<]+)/g, (m, pre, url) =>
    `${pre}<a class="gx-link" href="${url}" target="_blank" rel="noopener">SEC EDGAR filing ↗</a>`);
  s = s.replace(/\(?\bchunk[_ ]id[:\s]+([0-9a-f]{6,64})(?:…|\.\.\.)?\)?/gi, (m, id) => {
    const p = ctx.paragraphs.find(x => x.chunk_id.startsWith(id.toLowerCase()));
    if (!p) return "";
    return ` <span class="fs-cite clickable gx-para-ref" data-gx-open-chunk="${p.chunk_id}" title="${escapeHtml(gxLabel(p))}">¶ ${escapeHtml(p.ticker)} FY${p.fiscal_year}</span>`;
  });
  s = s.replace(/\[([A-Z]{1,6}) \| (FY\d{4}(?: Q[1-4])?)((?: \| [^\]\n|]+){1,3})\]/g, (m, tk, fy, rest) => {
    const parts = rest.split("|").map(x => gxUnescape(x.trim())).filter(Boolean);
    const label = [tk, fy, ...parts].join(" · ");
    return `<span class="fs-cite clickable gx-cite" data-gx-cite="${escapeHtml([tk, fy, ...parts].join("|"))}" data-exid="${ctx.exid}">${escapeHtml(label)}</span>`;
  });
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  s = s.replace(/\*\*([^*]+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>");
  s = s.replace(/(&quot;|“)([^"“”]{40,}?)(&quot;|”)/g, (m, o, q) => {
    const plain = gxUnescape(q);
    const core = gxNorm(gxQuoteCore(plain));
    const hit = core.length >= 20 ? ctx.paragraphs.find(p => gxNorm(p.chunk_text).includes(core)) : null;
    if (!hit) return `<span class="gx-quote">“${q}”</span>`;
    const idx = ctx.quotes.push({ quote: plain, chunk_id: hit.chunk_id }) - 1;
    return `<span class="gx-quote linked" data-gx-quote="${idx}" data-exid="${ctx.exid}" title="Open the source paragraph">“${q}”</span>`;
  });
  return s;
}

// Genie occasionally leaves its own citation markers unrendered:
//   *[unrendered :citation[<statement_id>) ... ]]*
// The id is a step's statement_id, so the marker becomes a link to that step.
function gxNormalizeGenieText(text) {
  return String(text || "")
    .replace(/\*?\[unrendered\s*:citation\[([0-9a-f-]{36})\)?\]?/g, (m, id) => ` @@stmt:${id}@@ `)
    .replace(/\]\]\*/g, "]");
}

function gxCompactNumber(cell) {
  const t = cell.trim();
  if (!/^-?\d+(\.\d+)?(E[+-]?\d+)?$/i.test(t)) return cell;
  const n = Number(t);
  if (Math.abs(n) >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (/\.\d{3,}/.test(t)) return n.toFixed(2);
  return cell;
}

function gxMarkdown(text, ctx) {
  const lines = escapeHtml(gxNormalizeGenieText(text)).split("\n");
  const out = [];
  let list = null, para = [], table = [];
  const flushPara = () => { if (para.length) { out.push(`<p>${gxInline(para.join(" "), ctx)}</p>`); para = []; } };
  const flushList = () => { if (list) { out.push(`<${list.tag}>${list.items.map(i => `<li>${gxInline(i, ctx)}</li>`).join("")}</${list.tag}>`); list = null; } };
  const flushTable = () => {
    if (!table.length) return;
    const rows = table.filter(r => !/^\|\s*:?-{2,}/.test(r)).map(r => r.replace(/^\||\|$/g, "").split("|").map(c => c.trim()));
    const [head, ...body] = rows;
    out.push(`<div class="gx-table-wrap"><table class="gx-table"><thead><tr>${head.map(h => `<th>${gxInline(h, ctx)}</th>`).join("")}</tr></thead><tbody>${body.map(r => `<tr>${r.map(c => `<td>${gxInline(gxCompactNumber(c), ctx)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
    table = [];
  };
  for (const raw of lines) {
    const line = raw.replace(/\s+$/, "");
    if (/^\s*\|.*\|/.test(line)) {
      flushPara(); flushList();
      const m = line.match(/^(\s*\|.*\|)\s*(#{1,4}\s+.*)$/);
      if (m) { table.push(m[1].trim()); flushTable(); out.push(`<h3>${gxInline(m[2].replace(/^#+\s+/, ""), ctx)}</h3>`); continue; }
      table.push(line.trim());
      continue;
    }
    flushTable();
    let m;
    if (!line.trim()) { flushPara(); flushList(); continue; }
    if ((m = line.match(/^(#{1,4})\s+(.*)$/))) {
      flushPara(); flushList();
      out.push(`<h${m[1].length <= 2 ? 2 : 3}>${gxInline(m[2], ctx)}</h${m[1].length <= 2 ? 2 : 3}>`);
      continue;
    }
    if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
      flushPara();
      if (!list || list.tag !== "ul") { flushList(); list = { tag: "ul", items: [] }; }
      list.items.push(m[1]);
      continue;
    }
    if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
      flushPara();
      if (!list || list.tag !== "ol") { flushList(); list = { tag: "ol", items: [] }; }
      list.items.push(m[1]);
      continue;
    }
    if ((m = line.match(/^\s*&gt;\s?(.*)$/))) {
      flushPara(); flushList();
      out.push(`<blockquote class="gx-bq">${gxInline(m[1], ctx)}</blockquote>`);
      continue;
    }
    if (list && /^\s{2,}/.test(raw)) { list.items[list.items.length - 1] += " " + line.trim(); continue; }
    flushList();
    para.push(line.trim());
  }
  flushTable(); flushPara(); flushList();
  return out.join("\n");
}

// ────── Trace panel ──────
function gxStepResult(step, exid) {
  if (step.status === "running") return `<div class="gx-running">Running on SQL warehouse…</div>`;
  if (step.sql_error) return `<div class="gx-failed">This step failed on the SQL warehouse, so Genie had no rows from it:<br><code>${escapeHtml(step.sql_error.slice(0, 400))}</code></div>`;
  if (step.enrich_error) return `<div class="gx-note">Result lookup failed: ${escapeHtml(step.enrich_error)}</div>`;

  if (step.kind === "filing_search") {
    const ps = step.paragraphs || [];
    if (!ps.length) return `<div class="gx-note">No paragraphs matched.</div>`;
    return `<div class="gx-hits">${ps.map(p => `
      <button type="button" class="gx-hit" data-gx-open-chunk="${p.chunk_id}">
        <span class="r">#${p.rank ?? "–"}</span>
        <span class="l">${escapeHtml(gxLabel(p))}</span>
        <span class="t">${escapeHtml((p.chunk_text || "").replace(/\s+/g, " ").slice(0, 110))}…</span>
        <span class="s">${gxEngineTag(p)}</span>
      </button>`).join("")}</div>`;
  }

  const cols = step.columns || [];
  const rows = step.rows || [];
  let html = "";
  if (cols.length && rows.length) {
    const shown = rows.slice(0, 12);
    html += `<div class="gx-table-wrap"><table class="gx-table compact"><thead><tr>${cols.map(c => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>
      <tbody>${shown.map(r => `<tr>${r.map((v, i) => `<td>${escapeHtml(gxFmtCell(cols[i], v))}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    if (rows.length > shown.length) html += `<div class="gx-note">${rows.length - shown.length} more rows</div>`;
  } else if (step.preview) {
    html += `<pre class="gx-pre">${escapeHtml(step.preview)}</pre>`;
  } else {
    html += `<div class="gx-note">No rows returned.</div>`;
  }
  if (step.kind === "metric_view" && step.lineage) {
    const files = step.source_filings || [];
    html += `
      <div class="gx-lineage">
        <span class="k">Lineage</span>
        <code>${escapeHtml(step.asset)}</code><span class="arrow">←</span>
        <code>${escapeHtml(step.lineage.base_table)}</code><span class="arrow">←</span>
        <span>${escapeHtml(step.lineage.origin)}</span>
      </div>
      ${files.length ? `<div class="gx-filings"><span class="k">Filed in</span>${files.map(f => `
        <a class="gx-chip" href="${escapeHtml(f.sec_url)}" target="_blank" rel="noopener"
           title="${escapeHtml(f.accession_number)} · filed ${escapeHtml(f.filing_date || "")}">
          ${escapeHtml(f.ticker)} FY${f.fiscal_year}${f.fiscal_quarter ? " Q" + f.fiscal_quarter : ""} ${escapeHtml(f.filing_type)} ↗</a>`).join("")}
      </div>` : ""}`;
  }
  return html;
}

function gxRenderTrace(msg, exid) {
  const steps = msg.steps || [];
  const running = msg.streaming;
  const elapsed = msg.elapsed_s != null ? `${msg.elapsed_s.toFixed(1)}s` : `${((Date.now() - msg.t0) / 1000).toFixed(0)}s`;
  const status = running
    ? (steps.length ? `Working · step ${steps.length}` : "Genie is planning…")
    : `${steps.length} step${steps.length !== 1 ? "s" : ""} · Genie Agent`;
  const planHtml = (msg.plan || []).map(p => `
    <div class="fs-step gx-plan"><div class="fs-marker">◇</div><div class="body"><em>${escapeHtml(p)}</em></div><div class="ms"></div></div>`).join("");
  const stepsHtml = steps.map((s, i) => {
    const open = GX.openSql.has(s.call_id) ? " open" : "";
    const dur = s.t_done != null && s.t != null ? `${(s.t_done - s.t).toFixed(1)}s` : "";
    return `
    <div class="fs-step gx-step" id="gx-step-${escapeHtml(s.call_id)}">
      <div class="fs-marker ${s.status === "running" ? "gx-spin" : ""}${s.status === "failed" ? " gx-fail" : ""}">${s.status === "running" ? "" : (s.status === "failed" ? "✕" : "✓")}</div>
      <div class="body">
        <div class="gx-step-head">
          <span class="n">${i + 1}</span>
          <b>${escapeHtml(s.title)}</b>
          <span class="gx-kind k-${escapeHtml(s.kind)}">${escapeHtml(GX_KIND_LABEL[s.kind] || s.asset_type || "SQL")}</span>
          ${s.asset ? `<code class="gx-asset">${escapeHtml(s.asset)}</code>` : ""}
        </div>
        <details class="gx-sql" data-gx-sql="${escapeHtml(s.call_id)}"${open}>
          <summary>SQL Genie wrote${s.row_count != null && s.status !== "running" ? ` · ${s.row_count} row${s.row_count !== 1 ? "s" : ""}` : ""}</summary>
          <pre>${escapeHtml(s.sql)}</pre>
        </details>
        ${gxStepResult(s, exid)}
      </div>
      <div class="ms">${dur}</div>
    </div>`;
  }).join("");
  const collapsed = GX.collapsed.has(exid) ? " collapsed" : "";
  return `
    <div class="fs-agent gx-trace${collapsed}" data-exid="${exid}">
      <div class="fs-agent-head" data-gx-toggle="${exid}">
        <span class="fs-eyebrow" style="margin:0">How Genie answered</span>
        <span class="status"><span class="pulse${running ? "" : " done"}"></span>${escapeHtml(status)}</span>
        <span class="timing">${elapsed}</span>
        <span class="caret">▾</span>
      </div>
      <div class="fs-agent-body">${planHtml}${stepsHtml}${running && !steps.length && !(msg.plan || []).length ? `
        <div class="fs-loading" style="padding:10px 16px"><span class="dots"><span></span><span></span><span></span></span>Connecting to Genie…</div>` : ""}</div>
    </div>`;
}

// ────── Evidence ──────
function gxCollectParagraphs(msg) {
  const seen = new Set();
  const out = [];
  for (const s of msg.steps || []) {
    for (const p of s.paragraphs || []) {
      if (seen.has(p.chunk_id)) continue;
      seen.add(p.chunk_id);
      out.push(p);
    }
  }
  return out;
}

function gxRenderEvidence(paragraphs, citedIds, exid) {
  if (!paragraphs.length) return "";
  const cited = paragraphs.filter(p => citedIds.has(p.chunk_id));
  const rest = paragraphs.filter(p => !citedIds.has(p.chunk_id));
  const filings = new Set(paragraphs.map(p => p.filing_id));
  const card = (p, isCited) => `
    <div class="gx-para${isCited ? " cited" : ""}">
      <div class="gx-para-head">
        <span class="badge">${escapeHtml(p.filing_type || "")}</span>
        <span class="lbl">${escapeHtml(gxLabel(p))}</span>
        ${isCited ? `<span class="tag">quoted in answer</span>` : ""}
        <span class="rel">${gxEngineTag(p)}${p.relevance != null ? ` · score ${p.relevance.toFixed(3)}` : ""}</span>
      </div>
      <blockquote class="gx-para-text">${escapeHtml((p.chunk_text || "").replace(/\s+/g, " ").trim().slice(0, 460))}${(p.chunk_text || "").length > 460 ? "…" : ""}</blockquote>
      <div class="gx-para-foot">
        <span class="id" title="Paragraph id (chunk_id)">${escapeHtml(p.filing_id)} · ¶${p.chunk_index ?? "?"}</span>
        <span class="dates">period ${escapeHtml(p.period_end_date || "?")} · filed ${escapeHtml(p.filing_date || "?")}</span>
        <button type="button" class="gx-btn" data-gx-open-chunk="${p.chunk_id}">View in filing</button>
        <a class="gx-btn ghost" href="${escapeHtml(p.sec_url)}" target="_blank" rel="noopener">SEC EDGAR ↗</a>
      </div>
    </div>`;
  return `
    <div class="fs-h">
      <h3>Source paragraphs</h3>
      <div class="rule"></div>
      <span class="badge">${paragraphs.length} paragraph${paragraphs.length !== 1 ? "s" : ""} · ${filings.size} filing${filings.size !== 1 ? "s" : ""}</span>
    </div>
    <div class="gx-evidence">${cited.map(p => card(p, true)).join("")}</div>
    ${rest.length ? `<details class="gx-more"><summary>${cited.length ? "Also retrieved" : "Retrieved"} · ${rest.length}</summary>
      <div class="gx-evidence">${rest.map(p => card(p, false)).join("")}</div></details>` : ""}`;
}

// ────── Exchange renderer (called from finsage.js renderThread) ──────
function renderGenieExchange(msg, exid) {
  const paragraphs = gxCollectParagraphs(msg);
  GX.quotes[exid] = [];
  const ctx = { exid, steps: msg.steps || [], paragraphs, quotes: GX.quotes[exid] };
  let html = gxRenderTrace(msg, exid);
  if (msg.error) html += `<div class="fs-error">${escapeHtml(msg.error)}</div>`;
  if (msg.answer) {
    const answerHtml = wrapInlineNumbers(gxMarkdown(msg.answer, ctx));
    const citedIds = new Set(GX.quotes[exid].map(q => q.chunk_id));
    if (!citedIds.size) {
      const secLinks = msg.answer.match(/https:\/\/www\.sec\.gov\/[^)\s]+/g) || [];
      paragraphs.forEach(p => { if (secLinks.includes(p.sec_url)) citedIds.add(p.chunk_id); });
    }
    html += `
      <div class="fs-h">
        <h3>Answer</h3>
        <div class="rule"></div>
        <span class="badge">Genie · FinSage space</span>
      </div>
      <div class="fs-prose gx-answer">${answerHtml}</div>
      ${gxRenderEvidence(paragraphs, citedIds, exid)}`;
  } else if (msg.streaming && (msg.steps || []).length) {
    html += `<div class="fs-loading"><span class="dots"><span></span><span></span><span></span></span>Genie is writing the answer…</div>`;
  }
  return html;
}

// ────── Paragraph viewer (modal) ──────
async function gxOpenParagraph(chunkId, quote) {
  const p = GX.paras[chunkId] || {};
  const reqSeq = ++modalRequestSeq;
  const badges = (q) => `
    <span class="fs-chip gold"><span class="ticker">${escapeHtml(q.ticker || "?")} · FY${q.fiscal_year ?? "?"}${q.fiscal_quarter ? " Q" + q.fiscal_quarter : ""}</span></span>
    <span class="fs-chip"><span class="ticker">${escapeHtml(q.filing_type || "")}</span></span>
    <span class="fs-chip"><span class="ticker">${escapeHtml(q.section_name || "")}</span></span>`;
  modalBadges.innerHTML = badges(p);
  modalBody.innerHTML = `<div class="fs-modal-loading">Loading the filing section…</div>`;
  modalBackdrop.classList.add("open");
  try {
    const res = await fetch(`/api/chunk?chunk_id=${encodeURIComponent(chunkId)}`);
    const d = await res.json();
    if (reqSeq !== modalRequestSeq) return;
    if (!res.ok || d.error) throw new Error(d.error || `HTTP ${res.status}`);
    modalBadges.innerHTML = badges(d);
    const section = d.section_text || "";
    const chunk = d.chunk_text || "";
    const head = `
      <div class="gx-modal-meta">
        <div><span class="k">Company</span>${escapeHtml(d.company_name || d.ticker)}</div>
        <div><span class="k">Filing</span><code>${escapeHtml(d.filing_id)}</code></div>
        <div><span class="k">Accession</span><code>${escapeHtml(d.accession_number || "")}</code></div>
        <div><span class="k">Period / filed</span>${escapeHtml(d.period_end_date || "?")} · ${escapeHtml(d.filing_date || "?")}</div>
        <div><span class="k">Paragraph</span><code>¶${d.chunk_index ?? "?"} · ${escapeHtml(chunkId.slice(0, 12))}…</code></div>
        <a class="gx-btn" href="${escapeHtml(d.sec_url)}" target="_blank" rel="noopener">Open original on SEC EDGAR ↗</a>
      </div>`;
    if (!section) {
      modalBody.innerHTML = head + `<div class="gx-note">Full section text is unavailable; showing the cited paragraph.</div><p><mark>${escapeHtml(chunk)}</mark></p>`;
      return;
    }
    const span = gxLocate(section, chunk);
    let qspan = null;
    if (quote) {
      const core = gxQuoteCore(quote);
      const inner = span ? gxLocate(section.slice(span[0], span[1]), core) : null;
      qspan = inner ? [span[0] + inner[0], span[0] + inner[1]] : gxLocate(section, core);
    }
    const cuts = new Set([0, section.length]);
    if (span) { cuts.add(span[0]); cuts.add(span[1]); }
    if (qspan) { cuts.add(qspan[0]); cuts.add(qspan[1]); }
    const pts = [...cuts].sort((a, b) => a - b);
    let body = "";
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1];
      const seg = escapeHtml(section.slice(a, b)).replace(/\n/g, "<br>");
      const inChunk = span && a >= span[0] && b <= span[1];
      const inQuote = qspan && a >= qspan[0] && b <= qspan[1];
      if (inQuote) body += `<mark class="gx-q">${seg}</mark>`;
      else if (inChunk) body += `<mark>${seg}</mark>`;
      else body += seg;
    }
    const note = span ? "" : `<div class="gx-note">The paragraph could not be aligned inside the section; it is shown above the section text.</div><p><mark>${escapeHtml(chunk)}</mark></p>`;
    modalBody.innerHTML = head + note + `<div class="gx-section">${body}</div>`;
    setTimeout(() => {
      const target = modalBody.querySelector("mark.gx-q") || modalBody.querySelector(".gx-section mark");
      if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 80);
  } catch (err) {
    if (reqSeq !== modalRequestSeq) return;
    modalBody.innerHTML = `<div class="fs-modal-error">Could not load the paragraph: ${escapeHtml(err.message || String(err))}</div>`;
  }
}

function gxFlashStep(callId) {
  const el = document.getElementById(`gx-step-${callId}`);
  if (!el) return;
  const trace = el.closest(".gx-trace");
  if (trace && trace.classList.contains("collapsed")) {
    trace.classList.remove("collapsed");
    GX.collapsed.delete(trace.dataset.exid);
  }
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.remove("gx-flash");
  void el.offsetWidth;
  el.classList.add("gx-flash");
}

function gxResolveCite(exid, key) {
  const cur = getCurrentThread();
  const ex = cur ? getThreadExchanges()[parseInt(String(exid).replace("ex-", ""), 10)] : null;
  const msg = ex && ex.asstMsg;
  if (!msg) return;
  const [tk, fyRaw, ...rest] = key.split("|");
  const fy = parseInt(fyRaw.replace(/^FY/, ""), 10);
  const fq = (fyRaw.match(/Q([1-4])/) || [])[1];
  if (rest.some(r => r.toLowerCase() === "metrics")) {
    const st = (msg.steps || []).find(s => s.kind === "metric_view" &&
      ((s.source_filings || []).some(f => f.ticker === tk && f.fiscal_year === fy) || s.sql.includes(`'${tk}'`)));
    if (st) gxFlashStep(st.call_id);
    return;
  }
  const form = rest.find(r => /^10-[KQ]/.test(r));
  const section = rest.find(r => !/^10-[KQ]/.test(r));
  const ps = gxCollectParagraphs(msg).filter(p => p.ticker === tk && p.fiscal_year === fy &&
    (!form || p.filing_type === form.slice(0, 4)) && (!section || p.section_name === section) &&
    (!fq || String(p.fiscal_quarter) === fq));
  const quoted = new Set((GX.quotes[exid] || []).map(q => q.chunk_id));
  const best = ps.find(p => quoted.has(p.chunk_id)) || ps[0];
  if (best) gxOpenParagraph(best.chunk_id);
}

// Delegated handlers — renderThread rebuilds the DOM on every streamed event.
thread.addEventListener("click", (e) => {
  const t = e.target.closest("[data-gx-open-chunk],[data-gx-call],[data-gx-quote],[data-gx-cite],[data-gx-toggle],details.gx-sql > summary");
  if (!t) return;
  if (t.matches("details.gx-sql > summary")) {
    const id = t.parentElement.dataset.gxSql;
    if (t.parentElement.open) GX.openSql.delete(id); else GX.openSql.add(id);
    return;
  }
  if (t.dataset.gxToggle) {
    const exid = t.dataset.gxToggle;
    const trace = t.closest(".gx-trace");
    trace.classList.toggle("collapsed");
    if (trace.classList.contains("collapsed")) GX.collapsed.add(exid); else GX.collapsed.delete(exid);
    return;
  }
  if (t.dataset.gxOpenChunk) { gxOpenParagraph(t.dataset.gxOpenChunk); return; }
  if (t.dataset.gxCall) { gxFlashStep(t.dataset.gxCall); return; }
  if (t.dataset.gxQuote) {
    const q = (GX.quotes[t.dataset.exid] || [])[parseInt(t.dataset.gxQuote, 10)];
    if (q) gxOpenParagraph(q.chunk_id, q.quote);
    return;
  }
  if (t.dataset.gxCite) gxResolveCite(t.dataset.exid, t.dataset.gxCite);
});
