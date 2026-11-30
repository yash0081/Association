"""Self-contained HTML viewer for ``doc.json`` (no external assets, no build step).

    html = render_html(sidecar)

Layout:
  - Left rail: ordered functional decompositions (rows) as stack cards, with their column steps.
  - Main workspace: clicking a row shows its subfunctional decompositions (ordered columns) stacked vertically,
    each split into design writing / EARS requirements on the left and linked code blocks / slices on the right.
  - Clicking a requirement highlights the cited code block(s) and exact line ranges; clicking a code block or
    any cross-reference (uses, interfaces, collapsed reveals, nested blocks, open issues) jumps directly to it.
"""
from __future__ import annotations

import json

_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --bg: #0e1116;
  --panel: #151a22;
  --panel-2: #1b222d;
  --border: #273142;
  --border-hi: #4b7bec;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #58a6ff;
  --accent-soft: rgba(88, 166, 255, 0.14);
  --green: #3fb950;
  --green-bg: rgba(63, 185, 80, 0.14);
  --amber: #d29922;
  --amber-bg: rgba(210, 153, 34, 0.16);
  --red: #f85149;
  --red-bg: rgba(248, 81, 73, 0.15);
  --purple: #bc8cff;
  --purple-bg: rgba(188, 140, 255, 0.14);
  --cite-bg: rgba(88, 166, 255, 0.22);
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.5; height: 100%; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code { font-family: var(--mono); font-size: 12.5px; }

.topbar {
  position: sticky; top: 0; z-index: 30;
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
  padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
}
.runbar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  padding: 8px 18px; background: #11161e; border-bottom: 1px solid var(--border);
}
.runbar label { font-size: 11.5px; color: var(--muted); display: flex; align-items: center; gap: 5px; }
.runbar input[type="text"] {
  background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px;
  padding: 5px 9px; font-family: var(--mono); font-size: 12px;
}
.runbar input.repo-in { width: 290px; }
.runbar input.ref-in { width: 105px; }
.run-btn {
  background: #238636; color: #fff; border: 1px solid rgba(255,255,255,0.12); border-radius: 6px;
  padding: 5px 14px; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
.run-btn:hover { background: #2ea043; }
.run-btn:disabled { opacity: 0.5; cursor: not-allowed; }
.run-status { font-family: var(--mono); font-size: 12px; color: var(--muted); margin-left: 6px; }
.run-log {
  padding: 10px 18px; background: #0b0e14; border-bottom: 1px solid var(--border);
  font-family: var(--mono); font-size: 12px; color: var(--muted); max-height: 150px; overflow-y: auto; white-space: pre-wrap;
}
.title-wrap { display: flex; align-items: baseline; gap: 10px; min-width: 0; }
.title { font-weight: 600; font-size: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.meta-pill { font-family: var(--mono); font-size: 11.5px; color: var(--muted); background: var(--panel-2); border: 1px solid var(--border); padding: 2px 7px; border-radius: 999px; }
.tabs { display: flex; gap: 6px; flex-shrink: 0; }
.tab {
  background: transparent; color: var(--muted); border: 1px solid transparent;
  padding: 5px 11px; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 500;
}
.tab:hover { color: var(--text); background: var(--panel-2); }
.tab.active { color: var(--text); background: var(--accent-soft); border-color: var(--border-hi); }
.badge {
  display: inline-block; font-family: var(--mono); font-size: 11px; padding: 1px 6px; border-radius: 999px;
  background: var(--panel-2); color: var(--muted); border: 1px solid var(--border); margin-left: 4px;
}
.badge.changed { color: var(--green); background: var(--green-bg); border-color: rgba(63,185,80,0.35); }
.badge.slice { color: var(--purple); background: var(--purple-bg); border-color: rgba(188,140,255,0.35); }
.badge.warn { color: var(--amber); background: var(--amber-bg); border-color: rgba(210,153,34,0.35); }
.badge.err { color: var(--red); background: var(--red-bg); border-color: rgba(248,81,73,0.35); }

.layout { display: grid; grid-template-columns: 290px 1fr; height: calc(100vh - 49px); }
.sidebar {
  border-right: 1px solid var(--border); background: var(--panel); overflow-y: auto; padding: 14px 12px;
}
.sidebar h3 {
  margin: 4px 6px 10px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted);
}
.row-card {
  display: block; width: 100%; text-align: left; cursor: pointer;
  background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 11px; margin-bottom: 8px; color: var(--text); transition: border-color 0.12s, background 0.12s;
}
.row-card:hover { border-color: #3d4f6a; }
.row-card.active { border-color: var(--border-hi); background: rgba(88, 166, 255, 0.1); box-shadow: inset 3px 0 0 var(--accent); }
.row-card.unchanged { opacity: 0.65; padding: 7px 10px; }
.row-card-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 4px; }
.row-id { font-family: var(--mono); font-size: 12px; font-weight: 700; color: var(--accent); }
.row-name { font-weight: 600; font-size: 13.5px; margin-bottom: 5px; }
.col-chain { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.col-chip {
  font-family: var(--mono); font-size: 10.5px; padding: 1px 5px; border-radius: 4px;
  background: var(--bg); border: 1px solid var(--border); color: var(--muted);
}
.arrow { color: var(--muted); font-size: 10px; }

.main { overflow-y: auto; padding: 20px 24px 64px; }
.summary-bar {
  display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 18px;
  padding: 12px 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
}
.stat { padding-right: 14px; border-right: 1px solid var(--border); }
.stat:last-child { border-right: none; }
.stat-v { font-weight: 700; font-size: 15px; font-family: var(--mono); }
.stat-k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }

.row-header {
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px 18px; margin-bottom: 18px;
}
.row-header h1 { margin: 0 0 6px; font-size: 20px; display: flex; align-items: center; gap: 10px; }
.row-overview { color: var(--muted); margin: 0 0 10px; }
.row-req {
  background: var(--panel-2); border-left: 3px solid var(--accent); padding: 9px 12px; border-radius: 0 6px 6px 0;
  margin: 8px 0 12px; font-size: 13.5px;
}
.step-strip { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 8px; }
.step-btn {
  display: inline-flex; align-items: center; gap: 6px; cursor: pointer;
  background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
  padding: 4px 10px; border-radius: 6px; font-size: 12.5px;
}
.step-btn:hover { border-color: var(--accent); }
.step-num { font-family: var(--mono); font-size: 11px; color: var(--accent); font-weight: 700; }

.cell-section {
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
  margin-bottom: 18px; overflow: hidden;
}
.cell-head {
  padding: 12px 16px; background: var(--panel-2); border-bottom: 1px solid var(--border);
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
}
.cell-title { font-weight: 600; font-size: 15px; display: flex; align-items: center; gap: 8px; }
.cell-resp { width: 100%; font-size: 12.5px; color: var(--muted); margin-top: 2px; }
.uses-bar { display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 16px; border-bottom: 1px solid var(--border); background: rgba(21,26,34,0.6); font-size: 12px; }
.use-pill {
  display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 999px;
  background: var(--panel-2); border: 1px solid var(--border); color: var(--text); cursor: pointer; font-size: 12px;
}
.use-pill:hover { border-color: var(--accent); color: var(--accent); }

.cell-split { display: grid; grid-template-columns: minmax(320px, 42%) 1fr; min-height: 120px; }
@media (max-width: 1100px) { .cell-split { grid-template-columns: 1fr; } }
.pane-left { padding: 14px 16px; border-right: 1px solid var(--border); }
.pane-right { padding: 14px 16px; min-width: 0; }
.pane-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin: 0 0 10px; }

.req-card {
  background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 12px; margin-bottom: 10px; cursor: pointer; transition: border-color 0.12s, background 0.12s;
}
.req-card:hover { border-color: #3d4f6a; }
.req-card.selected { border-color: var(--accent); background: var(--accent-soft); }
.req-head { display: flex; align-items: center; gap: 6px; margin-bottom: 5px; flex-wrap: wrap; }
.req-id { font-family: var(--mono); font-size: 12px; font-weight: 700; color: var(--accent); }
.req-text { font-size: 13px; margin: 0 0 8px; }
.cite-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 4px; }
.cite-chip {
  font-family: var(--mono); font-size: 11px; padding: 2px 7px; border-radius: 4px;
  background: var(--bg); border: 1px solid var(--border); color: var(--accent); cursor: pointer;
}
.cite-chip:hover { border-color: var(--accent); background: var(--accent-soft); }
.test-chip {
  font-family: var(--mono); font-size: 11px; padding: 2px 7px; border-radius: 4px;
  background: var(--bg); border: 1px solid var(--border); color: var(--green); cursor: pointer;
}

.code-card {
  background: #0b0e14; border: 1px solid var(--border); border-radius: 8px;
  margin-bottom: 12px; overflow: hidden; transition: border-color 0.15s, box-shadow 0.15s;
}
.code-card.highlighted { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(88,166,255,0.28); }
.code-head {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 12px; background: var(--panel-2); border-bottom: 1px solid var(--border);
}
.code-name { font-family: var(--mono); font-weight: 600; font-size: 13px; }
.code-loc { font-family: var(--mono); font-size: 11.5px; color: var(--muted); }
.req-backlinks { display: flex; flex-wrap: wrap; gap: 4px; padding: 6px 12px; border-bottom: 1px solid var(--border); background: rgba(27,34,45,0.45); font-size: 11.5px; color: var(--muted); align-items: center; }
.code-body { overflow-x: auto; font-family: var(--mono); font-size: 12px; line-height: 1.5; padding: 6px 0; }
.cl { display: grid; grid-template-columns: 18px 46px 1fr; padding: 0 10px; white-space: pre; }
.cl.chg { background: var(--green-bg); }
.cl.cited { background: var(--cite-bg); }
.cl.chg.cited { background: rgba(88, 166, 255, 0.30); }
.cl.ctx { color: var(--muted); opacity: 0.75; }
.cl-m { color: var(--green); font-weight: 700; user-select: none; }
.cl.ctx .cl-m { color: var(--muted); }
.cl-n { color: var(--muted); text-align: right; padding-right: 10px; user-select: none; }
.cl-nested {
  padding: 2px 12px 2px 66px; color: var(--muted); font-style: italic; background: rgba(255,255,255,0.02);
  border-top: 1px dashed var(--border); border-bottom: 1px dashed var(--border);
}
.ctx-block { border-top: 1px solid var(--border); padding: 6px 0; background: rgba(255,255,255,0.015); }
.ctx-title { padding: 0 12px 4px; font-size: 11px; color: var(--muted); font-family: var(--sans); }
.note-box { padding: 7px 12px; border-top: 1px solid var(--border); background: var(--amber-bg); color: var(--text); font-size: 12.5px; }
.hist-box { padding: 6px 12px; border-top: 1px solid var(--border); font-size: 11.5px; color: var(--muted); }
.ref-card, .link-card {
  padding: 8px 12px; margin-bottom: 8px; border-radius: 6px;
  background: var(--panel-2); border: 1px dashed var(--border); font-size: 12.5px;
}
.link-card { border-color: rgba(188,140,255,0.45); background: var(--purple-bg); }

.plain-view { max-width: 1180px; margin: 0 auto; padding: 20px 24px 64px; }
table.iface { width: 100%; border-collapse: collapse; margin: 10px 0 22px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
table.iface th, table.iface td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); font-size: 12.5px; }
table.iface th { background: var(--panel-2); color: var(--muted); font-weight: 600; }
.issue-row { padding: 10px 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; margin-bottom: 8px; }
.pulse { animation: pulse 1.2s ease-out; }
@keyframes pulse { 0% { box-shadow: 0 0 0 3px var(--accent); } 100% { box-shadow: 0 0 0 0 transparent; } }
.empty { color: var(--muted); font-style: italic; font-size: 13px; }
</style>
</head>
<body>
<div class="topbar">
  <div class="title-wrap">
    <span class="title" id="doc-title"></span>
    <span class="meta-pill" id="doc-ref"></span>
  </div>
  <div class="tabs" id="tabs"></div>
</div>
<div id="runbar-wrap"></div>
<div id="runlog-wrap"></div>
<div id="app"></div>

<script id="doc-data" type="application/json">__DATA__</script>
<script id="app-cfg" type="application/json">__CFG__</script>
<script>
let DOC = JSON.parse(document.getElementById("doc-data").textContent);
const CFG = JSON.parse(document.getElementById("app-cfg").textContent);

const state = {
  tab: "decomp",
  rowId: null,
  selectedReq: null,
  highlightedItem: null,
  highlightedLines: null, // {anchor, start, end}
  running: false,
  runLog: [],
  runError: null,
};

let rowById = {}, hldRowById = {}, colById = {}, anchorIndex = {}, homeAnchorByBlock = {};

function rebuildIndexes() {
  rowById = {}; hldRowById = {}; colById = {}; anchorIndex = {}; homeAnchorByBlock = {};
  if (!DOC) return;
  rowById = Object.fromEntries((DOC.rows || []).map(r => [r.id, r]));
  hldRowById = Object.fromEntries(((DOC.hld && DOC.hld.rows) || []).map(r => [r.id, r]));
  colById = Object.fromEntries(((DOC.hld && DOC.hld.columns) || []).map(c => [c.id, c]));
  for (const r of DOC.rows || []) {
    anchorIndex[r.anchor] = { tab: "decomp", rowId: r.id, kind: "row" };
    for (const c of r.cells || []) {
      anchorIndex[c.anchor] = { tab: "decomp", rowId: r.id, cellId: c.anchor, kind: "cell" };
      for (const q of c.requirements || []) anchorIndex[q.anchor] = { tab: "decomp", rowId: r.id, cellId: c.anchor, kind: "req" };
      for (const it of c.items || []) {
        anchorIndex[it.anchor] = { tab: "decomp", rowId: r.id, cellId: c.anchor, kind: "item" };
        if (it.block && !homeAnchorByBlock[it.block]) homeAnchorByBlock[it.block] = it.anchor;
      }
    }
  }
  for (const p of DOC.interfaces || []) anchorIndex[p.anchor] = { tab: "interfaces", kind: "interface" };
  for (const group of ["supporting", "unplaced", "other"]) {
    for (const it of (DOC.supporting && DOC.supporting[group]) || []) {
      if (it.anchor) anchorIndex[it.anchor] = { tab: "supporting", kind: "item" };
      if (it.block && it.anchor && !homeAnchorByBlock[it.block]) homeAnchorByBlock[it.block] = it.anchor;
    }
  }
  for (const iss of (DOC.open_issues && DOC.open_issues.issues) || []) anchorIndex[iss.anchor] = { tab: "issues", kind: "issue" };
  const firstActive = (DOC.rows || []).find(r => !r.unchanged) || (DOC.rows || [])[0];
  state.rowId = firstActive ? firstActive.id : null;
}
rebuildIndexes();

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function shortBlock(b) {
  if (!b) return "";
  const i = b.indexOf("::");
  if (i < 0) return b;
  const tail = b.slice(i + 2);
  return tail || b.slice(0, i).split("/").pop();
}
function parseRange(str) {
  const m = String(str || "").match(/(\d+)(?:\s*-\s*(\d+))?/);
  if (!m) return null;
  const a = parseInt(m[1], 10), b = m[2] ? parseInt(m[2], 10) : a;
  return [a, b];
}

function jumpTo(anchor, opts = {}) {
  const loc = anchorIndex[anchor];
  if (!loc) return;
  state.tab = loc.tab;
  if (loc.rowId) state.rowId = loc.rowId;
  if (opts.reqId !== undefined) state.selectedReq = opts.reqId;
  if (opts.itemAnchor !== undefined) state.highlightedItem = opts.itemAnchor;
  state.highlightedLines = opts.lines ? { anchor: opts.itemAnchor || anchor, start: opts.lines[0], end: opts.lines[1] } : null;
  render();
  requestAnimationFrame(() => {
    const el = document.getElementById(anchor);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      el.classList.remove("pulse");
      void el.offsetWidth;
      el.classList.add("pulse");
    }
  });
}

function renderTopbar() {
  document.getElementById("doc-title").textContent = (DOC && DOC.meta && DOC.meta.title) || "Associations Design Doc";
  const ref = DOC && DOC.meta && (DOC.meta.base || DOC.meta.head) ? `${DOC.meta.base || "?"}..${DOC.meta.head || "?"}` : "";
  const refEl = document.getElementById("doc-ref");
  refEl.textContent = ref;
  refEl.style.display = ref ? "" : "none";
  if (!DOC) {
    document.getElementById("tabs").innerHTML = "";
    return;
  }
  const nIssues = ((DOC.open_issues && DOC.open_issues.issues) || []).length;
  const nSup = ["supporting", "unplaced", "other"].reduce((a, k) => a + (((DOC.supporting && DOC.supporting[k]) || []).length), 0);
  const tabs = [
    ["decomp", `Decompositions`, DOC.summary.rows],
    ["interfaces", `Interfaces`, (DOC.interfaces || []).length],
    ["supporting", `Supporting`, nSup],
    ["issues", `Open Issues`, nIssues],
  ];
  document.getElementById("tabs").innerHTML = tabs.map(([id, label, count]) =>
    `<button class="tab ${state.tab === id ? "active" : ""}" data-tab="${id}">${label}<span class="badge ${id === "issues" && count > 0 ? "warn" : ""}">${count}</span></button>`
  ).join("");
  document.querySelectorAll(".tab").forEach(btn => btn.onclick = () => { state.tab = btn.dataset.tab; render(); });
}

let pollTimer = null;

function renderRunbar() {
  const wrap = document.getElementById("runbar-wrap");
  const logWrap = document.getElementById("runlog-wrap");
  if (!CFG.live) { wrap.innerHTML = ""; logWrap.innerHTML = ""; return; }
  const repoVal = (document.getElementById("in-repo") || {}).value ?? (CFG.repo || "");
  const baseVal = (document.getElementById("in-base") || {}).value ?? (CFG.base || "HEAD~1");
  const headVal = (document.getElementById("in-head") || {}).value ?? (CFG.head || "HEAD");
  const cacheEl = document.getElementById("in-cache");
  const cacheVal = cacheEl ? cacheEl.checked : true;
  wrap.innerHTML = `
    <div class="runbar">
      <label>Repo <input id="in-repo" class="repo-in" type="text" value="${esc(repoVal)}" placeholder="/path/to/git/repo"></label>
      <label>Base <input id="in-base" class="ref-in" type="text" value="${esc(baseVal)}"></label>
      <label>Head <input id="in-head" class="ref-in" type="text" value="${esc(headVal)}"></label>
      <label><input id="in-cache" type="checkbox" ${cacheVal ? "checked" : ""}> Use cache</label>
      <button id="btn-run" class="run-btn" ${state.running ? "disabled" : ""}>${state.running ? "Running..." : "Run Pipeline"}</button>
      <span class="run-status" id="run-status">${state.running ? "Running stages..." : (state.runError ? "Error: " + esc(state.runError) : (state.runSummary || ""))}</span>
    </div>`;
  document.getElementById("btn-run").onclick = startRun;
  logWrap.innerHTML = state.runLog.length ? `<div class="run-log" id="run-log-box">${esc(state.runLog.join("\n"))}</div>` : "";
  const box = document.getElementById("run-log-box");
  if (box) box.scrollTop = box.scrollHeight;
}

async function startRun() {
  const repo = document.getElementById("in-repo").value.trim();
  const base = document.getElementById("in-base").value.trim() || "HEAD~1";
  const head = document.getElementById("in-head").value.trim() || "HEAD";
  const use_cache = document.getElementById("in-cache").checked;
  if (!repo) { state.runError = "Enter a repo path"; renderRunbar(); return; }
  state.running = true;
  state.runError = null;
  state.runSummary = "";
  state.runLog = [`starting pipeline for ${repo} (${base}..${head})...`];
  renderRunbar();
  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo, base, head, use_cache }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (!pollTimer) pollTimer = setInterval(pollStatus, 1000);
  } catch (e) {
    state.running = false;
    state.runError = String(e.message || e);
    renderRunbar();
  }
}

let lastDocVersion = 0;

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const st = await res.json();
    state.running = !!st.running;
    state.runLog = st.log || [];
    state.runError = st.error || null;
    state.runSummary = st.summary || "";
    if (st.running && !pollTimer) {
      pollTimer = setInterval(pollStatus, 1000);
    }
    if (!st.running && pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    if (st.doc_ready && (st.doc_version || 0) > lastDocVersion) {
      lastDocVersion = st.doc_version || 1;
      const dr = await fetch("/doc.json");
      if (dr.ok) {
        DOC = await dr.json();
        rebuildIndexes();
        render();
        return;
      }
    }
    renderRunbar();
  } catch (_) {}
}

function renderCodeCard(it) {
  const isHi = state.highlightedItem === it.anchor;
  const hl = state.highlightedLines && state.highlightedLines.anchor === it.anchor ? state.highlightedLines : null;
  const rows = [];
  for (const r of it.lines || []) rows.push(["l", r[0], r]);
  for (const n of it.nested || []) rows.push(["n", n[0], n]);
  rows.sort((a, b) => a[1] - b[1] || (a[0] < b[0] ? -1 : 1));

  const body = rows.map(([kind, _, r]) => {
    if (kind === "l") {
      const chg = r[2] ? "chg" : "";
      const cited = hl && r[0] >= hl.start && r[0] <= hl.end ? "cited" : "";
      return `<div class="cl ${chg} ${cited}"><span class="cl-m">${r[2] ? "+" : " "}</span><span class="cl-n">${r[0]}</span><span>${esc(r[1])}</span></div>`;
    }
    const tgt = homeAnchorByBlock[r[2]];
    const link = tgt ? ` <a href="#${esc(tgt)}" data-jump="${esc(tgt)}">→ view</a>` : "";
    return `<div class="cl-nested">… ${esc(shortBlock(r[2]))} (lines ${r[0]}-${r[1]})${link}</div>`;
  }).join("");

  const ctxHtml = (it.context || []).map(x => `
    <div class="ctx-block">
      <div class="ctx-title">Context (not owned): ${esc((x.names || []).join(", "))} (lines ${x.start}-${x.end})</div>
      <div class="code-body">${(x.lines || []).map(r => `<div class="cl ctx"><span class="cl-m">~</span><span class="cl-n">${r[0]}</span><span>${esc(r[1])}</span></div>`).join("")}</div>
    </div>`).join("");

  const notesHtml = (it.notes || []).map(n => `<div class="note-box">${esc(n)}</div>`).join("");
  const reqsHtml = (it.required_by || []).length ? `<div class="req-backlinks">Required by: ${it.required_by.map(rid => `<a href="#${esc(rid)}" class="cite-chip" data-jump-req="${esc(rid)}">${esc(rid)}</a>`).join("")}</div>` : "";
  const histHtml = (it.history || []).length && it.status === "changed" ? `<div class="hist-box">History: ${it.history.slice(0, 3).map(h => `<code>${esc(h.sha.slice(0, 7))}</code> ${esc(h.subject)}`).join(" · ")}</div>` : "";

  return `
    <div class="code-card ${isHi ? "highlighted" : ""}" id="${esc(it.anchor)}">
      <div class="code-head">
        <div>
          <span class="code-name">${esc(it.name || shortBlock(it.block) || it.file)}</span>
          ${it.kind === "slice" ? '<span class="badge slice">slice</span>' : ""}
          <span class="badge ${it.status === "changed" ? "changed" : ""}">${esc(it.status || "changed")}</span>
        </div>
        <span class="code-loc">${esc(it.file)}:${it.start}-${it.end}</span>
      </div>
      ${reqsHtml}
      <div class="code-body">${body || '<div class="cl-nested">(all lines owned by nested blocks)</div>'}</div>
      ${ctxHtml}
      ${notesHtml}
      ${histHtml}
    </div>`;
}

function renderCell(cell, idx) {
  const col = colById[cell.column] || {};
  const usesHtml = [
    ...(cell.uses || []).map(u => `<button class="use-pill" data-jump="${esc(u.cell)}">uses §${esc(u.cell)} (${u.calls.length})</button>`),
    ...(cell.used_by || []).map(u => `<button class="use-pill" data-jump="${esc(u.cell)}">used by §${esc(u.cell)} (${u.calls.length})</button>`),
    ...(cell.issues || []).map(iid => `<button class="use-pill" data-jump="issue-${esc(iid)}"><span class="badge warn">issue ${esc(iid)}</span></button>`),
  ].join("");

  const reqsHtml = (cell.requirements || []).map(q => {
    const sel = state.selectedReq === q.id ? "selected" : "";
    const cites = (q.cites || []).map(c =>
      `<button class="cite-chip" data-cite-req="${esc(q.id)}" data-cite-anchor="${esc(c.anchor || "")}" data-cite-lines="${esc(c.lines || "")}">${esc(shortBlock(c.block))} L${esc(c.lines)}</button>`
    ).join("");
    const tests = (q.tests || []).map(t => {
      const a = homeAnchorByBlock[t];
      return a ? `<button class="test-chip" data-jump="${esc(a)}">test: ${esc(shortBlock(t))}</button>` : `<span class="test-chip">test: ${esc(shortBlock(t))}</span>`;
    }).join("");
    return `
      <div class="req-card ${sel}" id="${esc(q.anchor)}" data-req-card="${esc(q.id)}" data-first-anchor="${esc((q.cites[0] && q.cites[0].anchor) || "")}" data-first-lines="${esc((q.cites[0] && q.cites[0].lines) || "")}">
        <div class="req-head">
          <span class="req-id">${esc(q.id)}</span>
          ${q.template ? `<span class="badge">${esc(q.template)}</span>` : ""}
          ${q.status === "stub" ? '<span class="badge warn">stub</span>' : ""}
        </div>
        <p class="req-text">${esc(q.text)}</p>
        ${cites ? `<div class="cite-row">${cites}</div>` : ""}
        ${tests ? `<div class="cite-row">${tests}</div>` : ""}
      </div>`;
  }).join("") || '<div class="empty">No requirements in this step.</div>';

  const linksHtml = (cell.links || []).map(l =>
    `<div class="link-card">${l.anchor ? `<a href="#${esc(l.anchor)}" data-jump="${esc(l.anchor)}">${esc(l.text)}</a>` : esc(l.text)}</div>`
  ).join("");
  const refsHtml = (cell.references || []).map(r => `
    <div class="ref-card">
      <strong>see <code>${esc(r.name)}</code></strong> (<code>${esc(r.file)}:${r.start}-${r.end}</code>)
      ${r.shown_in ? ` · <a href="#${esc(r.shown_in)}" data-jump="${esc(r.shown_in)}">jump to code →</a>` : ""}
      ${r.signature ? `<div><code>${esc(r.signature)}</code></div>` : ""}
      ${(r.notes || []).map(n => `<div>${esc(n)}</div>`).join("")}
    </div>`).join("");
  const itemsHtml = (cell.items || []).map(renderCodeCard).join("");

  return `
    <section class="cell-section" id="${esc(cell.anchor)}">
      <div class="cell-head">
        <div class="cell-title">
          <span class="step-num">Step ${idx + 1}</span>
          <span class="row-id">${esc(cell.id)}</span>
          <span>${esc(cell.name)}</span>
          <span class="badge">${esc(cell.column)}</span>
        </div>
        <div style="font-size:12px;color:var(--muted)">${(cell.requirements || []).length} reqs · ${(cell.items || []).length} blocks</div>
        ${col.responsibility ? `<div class="cell-resp">${esc(col.responsibility)}</div>` : ""}
      </div>
      ${usesHtml ? `<div class="uses-bar">${usesHtml}</div>` : ""}
      <div class="cell-split">
        <div class="pane-left">
          <div class="pane-label">Design writing / requirements</div>
          ${reqsHtml}
        </div>
        <div class="pane-right">
          <div class="pane-label">Code blocks &amp; slices</div>
          ${linksHtml}${itemsHtml}${refsHtml || (!itemsHtml && !linksHtml ? '<div class="empty">No code blocks in this step.</div>' : "")}
        </div>
      </div>
    </section>`;
}

function renderDecomp() {
  const activeRows = DOC.rows.filter(r => !r.unchanged);
  const unchangedRows = DOC.rows.filter(r => r.unchanged);
  const sel = rowById[state.rowId] || activeRows[0] || DOC.rows[0];

  const rowCard = (r) => {
    const h = hldRowById[r.id] || {};
    const cols = h.columns || (r.cells || []).map(c => c.column);
    const nReqs = (r.cells || []).reduce((a, c) => a + (c.requirements || []).length, 0);
    const nIss = (r.cells || []).reduce((a, c) => a + (c.issues || []).length, 0);
    return `
      <button class="row-card ${sel && sel.id === r.id ? "active" : ""} ${r.unchanged ? "unchanged" : ""}" data-row="${esc(r.id)}">
        <div class="row-card-head">
          <span class="row-id">${esc(r.id)}</span>
          <span>
            ${nReqs ? `<span class="badge">${nReqs} reqs</span>` : ""}
            ${nIss ? `<span class="badge warn">${nIss} issues</span>` : ""}
          </span>
        </div>
        <div class="row-name">${esc(r.name)}</div>
        ${cols.length ? `<div class="col-chain">${cols.map(c => `<span class="col-chip">${esc(c)}</span>`).join('<span class="arrow">→</span>')}</div>` : ""}
      </button>`;
  };

  const sidebar = `
    <aside class="sidebar">
      <h3>Functional Decompositions (${activeRows.length})</h3>
      ${activeRows.map(rowCard).join("")}
      ${unchangedRows.length ? `<h3>Unchanged Flows (${unchangedRows.length})</h3>${unchangedRows.map(rowCard).join("")}` : ""}
    </aside>`;

  const summary = `
    <div class="summary-bar">
      <div class="stat"><div class="stat-v">${DOC.summary.rows}</div><div class="stat-k">Flows</div></div>
      <div class="stat"><div class="stat-v">${DOC.summary.columns}</div><div class="stat-k">Components</div></div>
      <div class="stat"><div class="stat-v">${DOC.summary.cells}</div><div class="stat-k">Cells</div></div>
      <div class="stat"><div class="stat-v">${DOC.summary.requirements}</div><div class="stat-k">Requirements</div></div>
      <div class="stat"><div class="stat-v">${DOC.summary.changed_blocks}</div><div class="stat-k">Changed blocks</div></div>
    </div>`;

  let workspace = '<div class="empty">No rows in this doc.</div>';
  if (sel) {
    const steps = (sel.cells || []).map((c, i) =>
      `<button class="step-btn" data-jump="${esc(c.anchor)}"><span class="step-num">${i + 1}.</span>${esc(c.column)} ${esc(c.name)}</button>`
    ).join('<span class="arrow">→</span>');
    workspace = `
      <div class="row-header" id="${esc(sel.anchor)}">
        <h1><span class="row-id">${esc(sel.id)}</span> ${esc(sel.name)}</h1>
        ${sel.overview ? `<p class="row-overview">${esc(sel.overview)}</p>` : ""}
        ${sel.requirement && sel.requirement.text ? `<div class="row-req"><strong>${esc(sel.id)}</strong> ${esc(sel.requirement.text)}</div>` : ""}
        ${steps ? `<div class="step-strip">${steps}</div>` : '<div class="empty">No changed or context code in this flow.</div>'}
      </div>
      ${(sel.cells || []).map((c, i) => renderCell(c, i)).join("")}`;
  }

  return `<div class="layout">${sidebar}<main class="main">${summary}${workspace}</main></div>`;
}

function renderInterfaces() {
  const pairs = DOC.interfaces || [];
  if (!pairs.length) return '<div class="plain-view"><p class="empty">No cross-column interfaces.</p></div>';
  return `<div class="plain-view"><h2>Cross-Column Interfaces (${pairs.length} pairs)</h2>` + pairs.map(p => `
    <h3 id="${esc(p.anchor)}">${esc(p.from_column)} → ${esc(p.to_column)} (${p.count})</h3>
    <table class="iface">
      <thead><tr><th>Caller</th><th>Callee</th><th>Signature</th><th>Kind</th><th>Lines</th></tr></thead>
      <tbody>${p.interfaces.map(x => `
        <tr>
          <td>${x.caller_anchor ? `<a href="#${esc(x.caller_anchor)}" data-jump="${esc(x.caller_anchor)}"><code>${esc(shortBlock(x.caller))}</code></a>` : `<code>${esc(shortBlock(x.caller))}</code>`}</td>
          <td>${x.callee_anchor ? `<a href="#${esc(x.callee_anchor)}" data-jump="${esc(x.callee_anchor)}"><code>${esc(shortBlock(x.callee))}</code></a>` : `<code>${esc(shortBlock(x.callee))}</code>`}</td>
          <td><code>${esc(x.callee_signature || "")}</code></td>
          <td>${esc((x.kinds || []).join(", "))}</td>
          <td>${esc((x.lines || []).join(", "))}</td>
        </tr>`).join("")}
      </tbody>
    </table>`).join("") + `</div>`;
}

function renderSupporting() {
  const s = DOC.supporting || {};
  const parts = [];
  for (const [k, title] of [["supporting", "Supporting blocks"], ["unplaced", "Changed blocks not placed in any cell"], ["other", "Changed lines in no block"]]) {
    const arr = s[k] || [];
    if (!arr.length) continue;
    parts.push(`<h3>${title} (${arr.length})</h3>`);
    parts.push(arr.map(it => it.lines ? renderCodeCard(it) : `<div class="ref-card"><code>${esc(it.file)}</code>: ${it.lines || 0} changed lines (unrenderable)</div>`).join(""));
  }
  return `<div class="plain-view"><h2>Supporting code</h2>${parts.join("") || '<p class="empty">None.</p>'}</div>`;
}

function renderIssues() {
  const oi = DOC.open_issues || {};
  const list = (oi.issues || []).map(i => `
    <div class="issue-row" id="${esc(i.anchor)}">
      <strong>${esc(i.id)}</strong> <span class="badge warn">sev ${(i.severity || 0).toFixed(1)}</span>
      <span class="badge">${esc((i.types || []).join(", "))}</span>
      <div style="margin:6px 0">${esc(i.summary)}</div>
      <div class="cite-row">
        ${(i.cells || []).map(c => `<button class="cite-chip" data-jump="${esc(c)}">${esc(c)}</button>`).join("")}
      </div>
    </div>`).join("") || '<p class="empty">No open issues.</p>';
  return `<div class="plain-view"><h2>Open issues</h2><p style="color:var(--muted)">${esc(oi.status || "")}</p>${list}</div>`;
}

function bindEvents() {
  document.querySelectorAll("[data-row]").forEach(el => el.onclick = () => {
    state.rowId = el.dataset.row;
    state.selectedReq = null;
    state.highlightedItem = null;
    state.highlightedLines = null;
    render();
  });
  document.querySelectorAll("[data-jump]").forEach(el => el.onclick = (e) => {
    e.preventDefault();
    jumpTo(el.dataset.jump, { itemAnchor: el.dataset.jump });
  });
  document.querySelectorAll("[data-jump-req]").forEach(el => el.onclick = (e) => {
    e.preventDefault();
    jumpTo(el.dataset.jumpReq, { reqId: el.dataset.jumpReq });
  });
  document.querySelectorAll("[data-cite-anchor]").forEach(el => el.onclick = (e) => {
    e.stopPropagation();
    const a = el.dataset.citeAnchor;
    if (!a) return;
    jumpTo(a, { reqId: el.dataset.citeReq, itemAnchor: a, lines: parseRange(el.dataset.citeLines) });
  });
  document.querySelectorAll("[data-req-card]").forEach(el => el.onclick = () => {
    const a = el.dataset.firstAnchor;
    state.selectedReq = el.dataset.reqCard;
    if (a) {
      jumpTo(a, { reqId: el.dataset.reqCard, itemAnchor: a, lines: parseRange(el.dataset.firstLines) });
    } else {
      render();
    }
  });
}

function render() {
  renderTopbar();
  renderRunbar();
  const app = document.getElementById("app");
  if (!DOC) {
    app.innerHTML = '<div class="plain-view"><h2>No design doc loaded yet</h2><p class="empty">Enter a git repository path and base/head refs above, then click <strong>Run Pipeline</strong> to generate and explore its functional decompositions.</p></div>';
    return;
  }
  if (state.tab === "decomp") app.innerHTML = renderDecomp();
  else if (state.tab === "interfaces") app.innerHTML = renderInterfaces();
  else if (state.tab === "supporting") app.innerHTML = renderSupporting();
  else app.innerHTML = renderIssues();
  bindEvents();
}

render();
if (CFG.live) pollStatus();
</script>
</body>
</html>
"""


def render_html(sidecar: dict | None, *, live: bool = False, defaults: dict | None = None) -> str:
    """Render a ``doc.json`` sidecar dict (or ``None`` in live mode before a run) into a self-contained HTML page."""
    title = ((sidecar or {}).get("meta") or {}).get("title") or "Associations Design Doc"
    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Escape </ so embedded JSON can never close the <script> tag
    data = json.dumps(sidecar, ensure_ascii=False).replace("</", "<\\/")
    cfg = json.dumps({"live": live, **(defaults or {})}, ensure_ascii=False).replace("</", "<\\/")
    return _TEMPLATE.replace("__TITLE__", safe_title).replace("__DATA__", data).replace("__CFG__", cfg)
