// FinSage analyst review workflow — action bar under each finished Genie answer, and the
// レビュー一覧 view. Verdicts are stored in Lakebase Postgres through /api/reviews.
//
// Loaded after finsage.js and genie.js. genie.js calls gxRenderActions(msg, exid) when it renders a
// finished answer; renderThread rebuilds the DOM on every streamed event, so all per-answer UI state
// (selected verdict, draft note, save status) lives in RV.state and handlers are delegated.

const RV = {
  state: {},              // review key -> { status, note, savedNote, saving, savedAt, error, id, revision }
  convLoaded: new Set(),  // conversation ids whose saved reviews were fetched
  view: { open: false, filter: "", rows: [], summary: null, loading: false, error: "", queryMs: null },
};

const RV_STATUSES = [
  { value: "確認済み", cls: "ok", icon: "✓", hint: "引用元の開示資料と照合し、回答が正しいことを確認しました" },
  { value: "要フォロー", cls: "follow", icon: "!", hint: "追加の確認や調査が必要です" },
];

function rvNormQ(q) {
  return String(q || "").split(/\s+/).filter(Boolean).join(" ");
}

function rvFmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleString("ja-JP", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

// ────── Evidence collection ──────
function rvExchange(exid) {
  const i = parseInt(String(exid).replace("ex-", ""), 10);
  return getThreadExchanges()[i] || null;
}

function rvContext(msg, exid) {
  const cur = getCurrentThread();
  const ex = rvExchange(exid);
  if (!cur || !ex || !ex.userMsg) return null;
  const question = rvNormQ(ex.userMsg.content);
  const conversationId = cur.conversationId || `local:${cur.id}`;
  return { cur, question, conversationId, key: `${conversationId}|${question}` };
}

function rvCollectEvidence(msg, exid) {
  const paragraphs = gxCollectParagraphs(msg);
  let cited = new Set((GX.quotes[exid] || []).map(q => q.chunk_id));
  if (!cited.size) {
    const links = (msg.answer || "").match(/https:\/\/www\.sec\.gov\/[^)\s]+/g) || [];
    paragraphs.forEach(p => { if (links.includes(p.sec_url)) cited.add(p.chunk_id); });
  }
  if (!cited.size) cited = new Set(paragraphs.map(p => p.chunk_id));
  const citedParas = paragraphs.filter(p => cited.has(p.chunk_id));
  const filings = [];
  (msg.steps || []).forEach(s => (s.source_filings || []).forEach(f => filings.push(f)));
  const uniq = (xs) => [...new Set(xs.filter(x => x !== null && x !== undefined && x !== ""))];
  const years = uniq([...citedParas, ...filings].map(x => parseInt(x.fiscal_year, 10)).filter(n => !Number.isNaN(n)));
  return {
    tickers: uniq([...citedParas, ...filings].map(x => x.ticker)),
    fiscal_years: years.sort(),
    cited_chunk_ids: citedParas.map(p => p.chunk_id),
    cited_filing_ids: uniq([...citedParas, ...filings].map(x => x.filing_id)),
    sec_urls: uniq([...citedParas, ...filings].map(x => x.sec_url)).filter(u => /^https:\/\/www\.sec\.gov\//.test(u)),
  };
}

function rvAnswerExcerpt(answer) {
  return gxNormalizeGenieText(answer || "")
    .replace(/@@stmt:[0-9a-f-]+@@/g, "")
    .replace(/\\?\[\[(\d+)\]\([^)]*\)\\?\]/g, "")
    .replace(/\[[A-Z]{1,6} \| FY\d{4}[^\]\n]*\]/g, "")
    .replace(/\[([^\]\n]+?)\]\((https?:\/\/[^)\s]+)\)/g, "$1")
    .replace(/[*#>`]/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 1200);
}

// ────── Action bar ──────
function rvBarInner(key) {
  const st = RV.state[key] || {};
  const dirty = st.status && (st.note || "") !== (st.savedNote || "");
  let line = "";
  if (st.saving) line = `<span class="rv-save saving"><span class="rv-spin"></span>Lakebase に保存中…</span>`;
  else if (st.error) line = `<span class="rv-save err">保存に失敗しました：${escapeHtml(st.error)}</span>`;
  else if (dirty && st.savedAt) line = `<span class="rv-save dirty">メモの変更は未保存です</span>`;
  else if (st.savedAt) line = `<span class="rv-save ok">✓ 保存済み · ${escapeHtml(rvFmtTime(st.savedAt))}${st.revision > 1 ? ` · 改訂 ${st.revision}` : ""}</span>`;
  else line = `<span class="rv-save idle">判定を選ぶと Lakebase に記録されます</span>`;
  const btns = RV_STATUSES.map(s => `
    <button type="button" class="rv-status ${s.cls}${st.status === s.value ? " on" : ""}" data-rv-status="${s.value}"
            title="${escapeHtml(s.hint)}"${st.saving ? " disabled" : ""}><span class="i">${s.icon}</span>${s.value}</button>`).join("");
  return `
    <div class="rv-row">
      <div class="rv-btns">${btns}</div>
      <input class="rv-note" type="text" maxlength="2000" data-rv-note placeholder="メモ（任意）：確認した点、追加で調べること など"
             value="${escapeHtml(st.note || "")}"${st.saving ? " disabled" : ""} />
      <button type="button" class="gx-btn ghost rv-save-note" data-rv-save-note${dirty && !st.saving ? "" : " disabled"}>メモを保存</button>
    </div>
    <div class="rv-foot">${line}<button type="button" class="rv-open-list" data-rv-open-list>レビュー一覧を開く →</button></div>`;
}

function gxRenderActions(msg, exid) {
  const ctx = rvContext(msg, exid);
  if (!ctx) return "";
  if (!RV.state[ctx.key]) RV.state[ctx.key] = {};
  if (ctx.cur.conversationId && !RV.convLoaded.has(ctx.cur.conversationId)) rvLoadConversation(ctx.cur.conversationId);
  return `
    <div class="fs-h rv-h">
      <h3>アナリスト判定</h3>
      <div class="rule"></div>
      <span class="rv-lakebase" title="判定は Lakebase（Databricks マネージド Postgres）の analyst.reviews に保存されます">Lakebase</span>
    </div>
    <div class="rv-bar" data-rv-key="${escapeHtml(ctx.key)}" data-exid="${escapeHtml(exid)}">${rvBarInner(ctx.key)}</div>`;
}

function rvRepaint(key) {
  thread.querySelectorAll(".rv-bar").forEach(el => {
    if (el.dataset.rvKey === key) el.innerHTML = rvBarInner(key);
  });
}

async function rvLoadConversation(conversationId) {
  RV.convLoaded.add(conversationId);
  try {
    const res = await fetch(`/api/reviews?conversation_id=${encodeURIComponent(conversationId)}`);
    const d = await res.json();
    if (!res.ok || d.error) throw new Error(d.error || `HTTP ${res.status}`);
    for (const r of d.reviews || []) {
      const key = `${conversationId}|${rvNormQ(r.question)}`;
      const st = RV.state[key] || (RV.state[key] = {});
      if (st.savedAt || st.saving) continue;
      Object.assign(st, { status: r.status, note: r.note, savedNote: r.note, savedAt: r.updated_at, id: r.id, revision: r.revision });
      rvRepaint(key);
    }
  } catch (err) {
    RV.convLoaded.delete(conversationId);
    console.warn("Could not load saved reviews", err);
  }
}

async function rvSave(bar, status) {
  const key = bar.dataset.rvKey;
  const ex = rvExchange(bar.dataset.exid);
  const cur = getCurrentThread();
  const msg = ex && ex.asstMsg;
  if (!msg || !cur) return;
  const st = RV.state[key] || (RV.state[key] = {});
  const noteEl = bar.querySelector("[data-rv-note]");
  if (noteEl) st.note = noteEl.value;
  st.status = status;
  st.saving = true;
  st.error = "";
  rvRepaint(key);
  const body = {
    question: rvNormQ(ex.userMsg.content),
    answer_excerpt: rvAnswerExcerpt(msg.answer),
    status,
    note: (st.note || "").trim(),
    genie_conversation_id: cur.conversationId || `local:${cur.id}`,
    ...rvCollectEvidence(msg, bar.dataset.exid),
  };
  try {
    const res = await fetch("/api/reviews", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const d = await res.json();
    if (!res.ok || d.error) {
      const detail = d.error || (Array.isArray(d.detail) ? d.detail.map(x => x.msg).join("; ") : `HTTP ${res.status}`);
      throw new Error(detail);
    }
    const r = d.review;
    Object.assign(st, { status: r.status, note: r.note, savedNote: r.note, savedAt: r.updated_at, id: r.id, revision: r.revision });
    rvRefreshSidebarCount();
    if (RV.view.open) rvLoadList();
  } catch (err) {
    st.error = err.message || String(err);
  } finally {
    st.saving = false;
    rvRepaint(key);
  }
}

thread.addEventListener("click", (e) => {
  const t = e.target.closest("[data-rv-status],[data-rv-save-note],[data-rv-open-list]");
  if (!t) return;
  if (t.dataset.rvOpenList !== undefined) { rvOpenView(); return; }
  const bar = t.closest(".rv-bar");
  if (!bar || t.disabled) return;
  if (t.dataset.rvStatus) { rvSave(bar, t.dataset.rvStatus); return; }
  const st = RV.state[bar.dataset.rvKey] || {};
  if (st.status) rvSave(bar, st.status);
});

thread.addEventListener("input", (e) => {
  const t = e.target.closest("[data-rv-note]");
  if (!t) return;
  const bar = t.closest(".rv-bar");
  const key = bar.dataset.rvKey;
  const st = RV.state[key] || (RV.state[key] = {});
  st.note = t.value;
  const dirty = st.status && (st.note || "") !== (st.savedNote || "");
  const btn = bar.querySelector("[data-rv-save-note]");
  if (btn) btn.disabled = !dirty || !!st.saving;
  const line = bar.querySelector(".rv-save");
  if (line && st.savedAt && !st.saving && !st.error) {
    line.className = `rv-save ${dirty ? "dirty" : "ok"}`;
    line.textContent = dirty ? "メモの変更は未保存です" : `✓ 保存済み · ${rvFmtTime(st.savedAt)}${st.revision > 1 ? ` · 改訂 ${st.revision}` : ""}`;
  }
});

thread.addEventListener("keydown", (e) => {
  const t = e.target.closest("[data-rv-note]");
  if (!t || e.key !== "Enter" || e.isComposing) return;
  e.preventDefault();
  const bar = t.closest(".rv-bar");
  const st = RV.state[bar.dataset.rvKey] || {};
  if (st.status) rvSave(bar, st.status);
});

// ────── Review list view (レビュー一覧) ──────
const rvView = document.createElement("div");
rvView.id = "reviewView";
rvView.className = "rv-view";
canvas.appendChild(rvView);

const rvNavBtn = document.createElement("button");
rvNavBtn.type = "button";
rvNavBtn.className = "rv-nav";
rvNavBtn.id = "reviewNavBtn";
rvNavBtn.innerHTML = `<span class="i">☑</span><span>レビュー一覧</span><span class="rv-nav-count" title="要フォロー件数"></span>`;
newBtn.insertAdjacentElement("afterend", rvNavBtn);
rvNavBtn.addEventListener("click", () => (RV.view.open ? rvCloseView() : rvOpenView()));

function rvOpenView() {
  RV.view.open = true;
  app.classList.add("rv-open");
  rvNavBtn.classList.add("active");
  crumbCurrent.textContent = "レビュー一覧";
  closeModal();
  rvRenderView();
  rvLoadList();
  canvasScroll.scrollTop = 0;
}

function rvCloseView() {
  if (!RV.view.open) return;
  RV.view.open = false;
  app.classList.remove("rv-open");
  rvNavBtn.classList.remove("active");
  renderThread();
}

// Any navigation back to research closes the list view first.
document.addEventListener("click", (e) => {
  if (RV.view.open && e.target.closest("#newResearchBtn, .fs-item[data-thread-id], .fs-example")) rvCloseView();
}, true);
composer.addEventListener("submit", () => rvCloseView(), true);
composerInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && composerInput.value.trim()) rvCloseView();
}, true);

async function rvLoadList() {
  RV.view.loading = true;
  RV.view.error = "";
  rvRenderView();
  try {
    const qs = RV.view.filter ? `?status=${encodeURIComponent(RV.view.filter)}&limit=200` : "?limit=200";
    const [lr, sr] = await Promise.all([fetch(`/api/reviews${qs}`), fetch("/api/reviews/summary")]);
    const [ld, sd] = await Promise.all([lr.json(), sr.json()]);
    if (!lr.ok || ld.error) throw new Error(ld.error || `HTTP ${lr.status}`);
    RV.view.rows = ld.reviews || [];
    RV.view.queryMs = ld.query_ms;
    RV.view.lakebase = ld.lakebase;
    if (sr.ok && !sd.error) { RV.view.summary = sd; rvPaintNavCount(sd); }
  } catch (err) {
    RV.view.error = err.message || String(err);
  } finally {
    RV.view.loading = false;
    rvRenderView();
  }
}

function rvAccession(url) {
  const m = String(url).match(/\/(\d{10}-\d{2}-\d{6})-index\.htm/);
  return m ? m[1] : "filing";
}

function rvThreadFor(conversationId) {
  return state.threads.find(t => t.conversationId === conversationId) || null;
}

function rvRow(r) {
  const s = RV_STATUSES.find(x => x.value === r.status) || RV_STATUSES[0];
  const fy = (r.fiscal_years || []).map(y => `FY${y}`).join(", ");
  const paras = (r.cited_chunk_ids || []).slice(0, 6).map((id, i) => {
    const p = GX.paras[id];
    const label = p ? `¶${p.chunk_index ?? ""} ${p.ticker} FY${p.fiscal_year} ${p.filing_type}${p.fiscal_quarter && p.filing_type === "10-Q" ? " Q" + p.fiscal_quarter : ""}` : `¶ 段落 ${i + 1}`;
    return `<button type="button" class="rv-para" data-rv-chunk="${escapeHtml(id)}" title="${p ? escapeHtml(gxLabel(p)) : "根拠段落を開く"}">${escapeHtml(label)}</button>`;
  }).join("");
  const more = (r.cited_chunk_ids || []).length > 6 ? `<span class="rv-more">+${r.cited_chunk_ids.length - 6}</span>` : "";
  const links = (r.sec_urls || []).slice(0, 3).map(u =>
    `<a class="rv-edgar" href="${escapeHtml(u)}" target="_blank" rel="noopener" title="SEC EDGAR で原本を開く">EDGAR ${escapeHtml(rvAccession(u))} ↗</a>`).join("");
  const th = rvThreadFor(r.genie_conversation_id);
  return `
    <tr>
      <td><span class="rv-chip ${s.cls}"><span class="i">${s.icon}</span>${escapeHtml(r.status)}</span></td>
      <td class="rv-tk">${(r.tickers || []).map(t => `<span class="rv-ticker">${escapeHtml(t)}</span>`).join("") || "—"}<div class="rv-fy">${escapeHtml(fy)}</div></td>
      <td class="rv-q">
        <div class="q">${escapeHtml(r.question)}</div>
        ${r.answer_excerpt ? `<div class="a">${escapeHtml(r.answer_excerpt.slice(0, 180))}${r.answer_excerpt.length > 180 ? "…" : ""}</div>` : ""}
        ${th ? `<button type="button" class="rv-thread" data-rv-thread="${escapeHtml(th.id)}">スレッドを開く →</button>` : ""}
      </td>
      <td class="rv-n">${r.note ? escapeHtml(r.note) : `<span class="dim">—</span>`}</td>
      <td class="rv-ev">${paras}${more}<div class="rv-links">${links}</div></td>
      <td class="rv-t">${escapeHtml(rvFmtTime(r.updated_at))}<div class="dim">${escapeHtml(r.reviewer)}${r.revision > 1 ? ` · 改訂 ${r.revision}` : ""}</div></td>
    </tr>`;
}

function rvRenderView() {
  if (!RV.view.open) return;
  const v = RV.view;
  const sm = v.summary;
  const total = sm ? Object.values(sm.counts).reduce((a, b) => a + b, 0) : null;
  const lb = v.lakebase || (sm && sm.lakebase) || {};
  const filters = [{ value: "", label: "すべて", n: total }, ...RV_STATUSES.map(s => ({ value: s.value, label: s.value, n: sm ? sm.counts[s.value] : null, cls: s.cls }))];
  const follow = sm && sm.follow_up_tickers && sm.follow_up_tickers.length
    ? `<div class="rv-follow"><span class="k">要フォローの銘柄</span>${sm.follow_up_tickers.map(t => `<span class="rv-ticker">${escapeHtml(t.ticker)} <b>${t.n}</b></span>`).join("")}</div>` : "";
  let body;
  if (v.error) body = `<div class="fs-error">Lakebase からレビューを取得できませんでした：${escapeHtml(v.error)}</div>`;
  else if (v.loading && !v.rows.length) body = `<div class="fs-loading"><span class="dots"><span></span><span></span><span></span></span>Lakebase から読み込み中…</div>`;
  else if (!v.rows.length) body = `<div class="rv-empty">${v.filter ? `「${escapeHtml(v.filter)}」のレビューはまだありません。` : "まだレビューはありません。"}回答の下の「確認済み」「要フォロー」ボタンで判定を保存できます。</div>`;
  else body = `
    <div class="rv-table-wrap"><table class="rv-table">
      <thead><tr><th>判定</th><th>銘柄・年度</th><th>質問と回答</th><th>メモ</th><th>根拠（段落・原本）</th><th>更新</th></tr></thead>
      <tbody>${v.rows.map(rvRow).join("")}</tbody>
    </table></div>`;
  rvView.innerHTML = `
    <div class="rv-head">
      <div>
        <div class="fs-eyebrow">Analyst review</div>
        <h1 class="rv-title">レビュー一覧</h1>
        <p class="rv-sub">Genie の回答に対するアナリストの判定です。保存・一覧ともに Lakebase（Databricks マネージド Postgres）へ直接読み書きしています。</p>
      </div>
      <button type="button" class="gx-btn ghost rv-refresh" data-rv-refresh${v.loading ? " disabled" : ""}>${v.loading ? "読み込み中…" : "更新"}</button>
    </div>
    <div class="rv-meta">
      <span class="rv-lakebase big" title="Lakebase project ${escapeHtml(lb.project || "")} / branch ${escapeHtml(lb.branch || "")}">Lakebase</span>
      <code>${escapeHtml(lb.project || "finsage-reviews")} / ${escapeHtml(lb.branch || "production")} · ${escapeHtml(lb.database || "finsage")}.${escapeHtml(lb.table || "analyst.reviews")}</code>
      ${v.queryMs != null ? `<span class="dim">ライブ取得 · ${v.queryMs} ms</span>` : ""}
      ${sm ? `<span class="dim">監査ログ ${sm.events} 件</span>` : ""}
    </div>
    <div class="rv-filters">${filters.map(f => `
      <button type="button" class="rv-filter${f.cls ? " " + f.cls : ""}${v.filter === f.value ? " on" : ""}" data-rv-filter="${escapeHtml(f.value)}">${escapeHtml(f.label)}${f.n != null ? ` <b>${f.n}</b>` : ""}</button>`).join("")}
      ${follow}
    </div>
    ${body}`;
}

rvView.addEventListener("click", (e) => {
  const t = e.target.closest("[data-rv-filter],[data-rv-refresh],[data-rv-chunk],[data-rv-thread]");
  if (!t) return;
  if (t.dataset.rvChunk) { gxOpenParagraph(t.dataset.rvChunk); return; }
  if (t.dataset.rvThread) {
    rvCloseView();
    switchToThread(t.dataset.rvThread);
    renderSidebar();
    renderThread();
    return;
  }
  if (t.dataset.rvFilter !== undefined) { RV.view.filter = t.dataset.rvFilter; rvLoadList(); return; }
  if (t.dataset.rvRefresh !== undefined) rvLoadList();
});

function rvPaintNavCount(sm) {
  const n = sm && sm.counts ? sm.counts["要フォロー"] : 0;
  const el = rvNavBtn.querySelector(".rv-nav-count");
  el.textContent = n ? String(n) : "";
  el.style.display = n ? "" : "none";
}

async function rvRefreshSidebarCount() {
  try {
    const res = await fetch("/api/reviews/summary");
    const d = await res.json();
    if (res.ok && !d.error) rvPaintNavCount(d);
  } catch (err) { /* sidebar badge is decorative */ }
}

rvRefreshSidebarCount();
