"""Self-contained HTML viewer for a rendered design doc (``doc.json`` sidecar).

Simple, direct layout:
  - Top bar + live Run Pipeline bar (when served via ``./doc-serve``).
  - Left rail: ordered functional decompositions (rows) and their ordered steps (columns).
  - Main flow: for the selected row, ordered columns top-to-bottom; within each column,
    ordered code blocks/slices on the left paired directly beside their explanations
    (EARS requirements), inline supporting blocks, and called interfaces on the right.
"""
from __future__ import annotations

import json

_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #161922;
    --panel-2: #1c202c;
    --border: #282e3f;
    --text: #e6e9f2;
    --muted: #939bb0;
    --accent: #6ea8fe;
    --accent-bg: rgba(110, 168, 254, 0.13);
    --add-bg: rgba(46, 160, 67, 0.14);
    --add-bar: #3fb950;
    --warn: #d29922;
    --warn-bg: rgba(210, 153, 34, 0.14);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: var(--sans); font-size: 14px; line-height: 1.5;
    overflow-x: hidden;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }

  .topbar {
    position: sticky; top: 0; z-index: 30;
    display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
    padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .topbar h1 { margin: 0; font-size: 15px; font-weight: 600; }
  .pill {
    font-family: var(--mono); font-size: 11px; color: var(--muted);
    background: var(--panel-2); border: 1px solid var(--border);
    padding: 2px 8px; border-radius: 999px;
  }
  .pill.accent { color: var(--accent); border-color: var(--accent); background: var(--accent-bg); }
  .pill.warn { color: var(--warn); border-color: var(--warn); background: var(--warn-bg); }

  .runbar {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 8px 18px; background: var(--panel-2); border-bottom: 1px solid var(--border);
    font-size: 12px;
  }
  .runbar label { color: var(--muted); display: inline-flex; align-items: center; gap: 5px; }
  .runbar input[type="text"] {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 8px; font-family: var(--mono); font-size: 12px;
  }
  .runbar input.repo-in { width: 260px; max-width: 100%; }
  .runbar input.ref-in { width: 92px; }
  .run-btn {
    background: var(--accent); color: #0b1020; font-weight: 600; border: 0;
    border-radius: 6px; padding: 6px 14px; cursor: pointer; font-size: 12px;
  }
  .run-btn:disabled { opacity: 0.5; cursor: wait; }
  .run-status { color: var(--muted); font-family: var(--mono); font-size: 11px; margin-left: 4px; }
  .run-log {
    max-height: 130px; overflow-y: auto; background: #0a0c12; border-bottom: 1px solid var(--border);
    padding: 8px 18px; font-family: var(--mono); font-size: 11px; color: #b7c0d4; white-space: pre-wrap;
  }

  /* Main 2-column shell: slim left nav rail + full-width reading workspace */
  .shell {
    display: grid;
    grid-template-columns: 240px minmax(0, 1fr);
    min-height: calc(100vh - 90px);
  }
  .rail {
    border-right: 1px solid var(--border);
    background: var(--panel);
    padding: 12px;
    position: sticky; top: 44px;
    height: calc(100vh - 44px);
    overflow-y: auto;
    min-width: 0;
  }
  .rail-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted); margin: 4px 4px 10px;
  }
  .row-nav {
    border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; margin-bottom: 10px; background: var(--panel-2);
    cursor: pointer;
  }
  .row-nav.active { border-color: var(--accent); background: var(--accent-bg); }
  .row-nav-head { display: flex; align-items: baseline; gap: 6px; font-weight: 600; font-size: 13px; }
  .row-nav-id { font-family: var(--mono); font-size: 11px; color: var(--accent); }
  .col-links { margin-top: 8px; display: flex; flex-direction: column; gap: 4px; }
  .col-link {
    display: flex; justify-content: space-between; gap: 6px;
    font-size: 12px; color: var(--muted); padding: 3px 6px; border-radius: 5px;
  }
  .col-link:hover { background: rgba(255,255,255,0.05); color: var(--text); text-decoration: none; }
  .col-link-id { font-family: var(--mono); font-size: 11px; color: var(--accent); margin-right: 4px; }

  .workspace {
    min-width: 0;
    padding: 20px 24px 60px;
    max-width: 1500px;
  }
  .row-banner {
    margin-bottom: 22px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .row-banner h2 { margin: 0 0 6px; font-size: 20px; }
  .row-banner p { margin: 0; color: var(--muted); font-size: 13px; max-width: 90ch; }

  .col-section {
    margin-bottom: 32px;
    scroll-margin-top: 70px;
  }
  .col-header {
    display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap;
    padding: 10px 14px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px 8px 0 0;
  }
  .col-header h3 { margin: 0; font-size: 15px; }
  .col-header .col-id { font-family: var(--mono); font-size: 12px; color: var(--accent); font-weight: 600; }
  .col-header .col-meta { margin-left: auto; font-size: 12px; color: var(--muted); font-family: var(--mono); }

  /* Each ordered code block paired directly beside its explanation + supporting/called blocks */
  .block-pair {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    border: 1px solid var(--border);
    border-top: 0;
    background: var(--bg);
    scroll-margin-top: 70px;
  }
  .block-pair:last-child { border-radius: 0 0 8px 8px; }
  .block-pair.pulse { animation: pulse 1.1s ease-out; }
  @keyframes pulse { 0% { box-shadow: 0 0 0 3px var(--accent); } 100% { box-shadow: 0 0 0 0 transparent; } }

  .block-code-col {
    min-width: 0;
    border-right: 1px solid var(--border);
    display: flex; flex-direction: column;
  }
  .block-bar {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 7px 12px;
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
    font-family: var(--mono); font-size: 12px;
  }
  .block-name { font-weight: 600; color: var(--text); word-break: break-word; }
  .block-loc { color: var(--muted); font-size: 11px; margin-left: auto; }
  .code-scroll {
    overflow-x: auto;
    max-width: 100%;
    background: #0b0d13;
    flex: 1;
  }
  .code-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono); font-size: 12px; line-height: 1.45;
  }
  .code-table td { padding: 0 6px; vertical-align: top; }
  .code-table td.ln {
    width: 1%; white-space: nowrap; text-align: right;
    color: #5a6378; user-select: none; padding-left: 10px;
  }
  .code-table td.mk {
    width: 1%; white-space: nowrap; user-select: none; color: #5a6378;
  }
  .code-table td.tx {
    white-space: pre-wrap; word-break: break-word; color: #dbe2f0;
  }
  .code-table tr.is-add td { background: var(--add-bg); }
  .code-table tr.is-add td.mk { color: var(--add-bar); font-weight: 700; }
  .code-table tr.is-ctx td.tx { color: #7e879c; }
  .code-table tr.is-fold td { color: var(--muted); font-style: italic; background: rgba(255,255,255,0.02); }

  .block-side-col {
    min-width: 0;
    padding: 12px 14px;
    background: var(--panel);
    display: flex; flex-direction: column; gap: 10px;
  }
  .side-label {
    font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted); margin-bottom: 4px;
  }
  .req-box {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 13px;
  }
  .req-head {
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
    margin-bottom: 4px; font-family: var(--mono); font-size: 11px; color: var(--accent);
  }
  .req-lines { color: var(--muted); }
  .req-text { color: var(--text); }

  .side-details {
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--panel-2);
    overflow: hidden;
  }
  .side-details summary {
    cursor: pointer; padding: 6px 10px;
    font-size: 12px; font-family: var(--mono); color: var(--text);
    list-style: none; display: flex; align-items: center; gap: 6px;
  }
  .side-details summary::-webkit-details-marker { display: none; }
  .side-details summary::before { content: "▸"; color: var(--muted); font-size: 10px; }
  .side-details[open] summary::before { content: "▾"; }
  .side-details-body { border-top: 1px solid var(--border); }

  .edge-list { display: flex; flex-direction: column; gap: 4px; }
  .edge-item {
    display: flex; align-items: baseline; gap: 6px; flex-wrap: wrap;
    font-size: 12px; padding: 4px 8px; border-radius: 5px;
    background: var(--panel-2); border: 1px solid var(--border);
  }
  .edge-item code { font-family: var(--mono); font-size: 11px; }

  .empty { color: var(--muted); font-size: 13px; }
  .extra-section {
    margin-top: 28px; border: 1px solid var(--border); border-radius: 8px;
    background: var(--panel); padding: 14px 16px;
  }
  .extra-section h3 { margin: 0 0 10px; font-size: 14px; }

  @media (max-width: 980px) {
    .shell { grid-template-columns: 1fr; }
    .rail { position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--border); }
    .block-pair { grid-template-columns: 1fr; }
    .block-code-col { border-right: 0; border-bottom: 1px solid var(--border); }
  }
</style>
</head>
<body>
<div class="topbar">
  <h1 id="doc-title">Associations Design Doc</h1>
  <span class="pill" id="doc-ref" style="display:none"></span>
  <span class="pill" id="doc-stats" style="display:none"></span>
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
  rowId: null,
  running: false,
  runLog: [],
  runError: null,
  runSummary: "",
};

let IDX = {};
function rebuildIndexes() {
  IDX = {
    rowByAnchor: new Map(),
    itemByAnchor: new Map(),
    anchorByBlock: new Map(),
    reqById: new Map(),
    supportingByParent: new Map(),
    attachedSupporting: new Set(),
    interfacesByCaller: new Map(),
  };
  if (!DOC) return;
  const rows = DOC.rows || [];
  if (!state.rowId || !rows.some(r => r.id === state.rowId)) {
    state.rowId = rows.length ? rows[0].id : null;
  }
  for (const r of rows) {
    for (const c of (r.cells || [])) {
      IDX.rowByAnchor.set(c.anchor, r.id);
      for (const rq of (c.requirements || [])) {
        IDX.reqById.set(rq.id, rq);
      }
      for (const it of (c.items || [])) {
        IDX.rowByAnchor.set(it.anchor, r.id);
        IDX.itemByAnchor.set(it.anchor, it);
        if (it.block && !IDX.anchorByBlock.has(it.block)) IDX.anchorByBlock.set(it.block, it.anchor);
      }
    }
  }
  // Index supporting blocks by their parent prefix (e.g. "reach/bfs.py::BlockReach.min_distance" -> "reach/bfs.py::BlockReach")
  for (const s of ((DOC.supporting && DOC.supporting.supporting) || [])) {
    IDX.itemByAnchor.set(s.anchor, s);
    const id = s.block || s.id || "";
    const parts = id.split("::");
    if (parts.length === 2 && parts[1].includes(".")) {
      const parent = parts[0] + "::" + parts[1].split(".").slice(0, -1).join(".");
      if (!IDX.supportingByParent.has(parent)) IDX.supportingByParent.set(parent, []);
      IDX.supportingByParent.get(parent).push(s);
    } else if (parts.length >= 1) {
      const modParent = parts[0] + "::";
      if (!IDX.supportingByParent.has(modParent)) IDX.supportingByParent.set(modParent, []);
      IDX.supportingByParent.get(modParent).push(s);
    }
  }
  // Index cross-column interface calls by caller_anchor
  for (const grp of (DOC.interfaces || [])) {
    for (const e of (grp.interfaces || [])) {
      if (!e.caller_anchor) continue;
      if (!IDX.interfacesByCaller.has(e.caller_anchor)) IDX.interfacesByCaller.set(e.caller_anchor, []);
      IDX.interfacesByCaller.get(e.caller_anchor).push({ ...e, from_column: grp.from_column, to_column: grp.to_column });
    }
  }
}
rebuildIndexes();

function fmtTypes(t) {
  if (!t) return "";
  if (Array.isArray(t)) return t.join(", ");
  if (typeof t === "object") return Object.entries(t).map(([k, v]) => v > 1 ? `${k}×${v}` : k).join(", ");
  return String(t);
}

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function shortName(id) {
  if (!id) return "";
  const [f, sym] = String(id).split("::");
  return sym ? `${f} :: ${sym}` : `${f} (module)`;
}

function jumpTo(anchor) {
  const targetRow = IDX.rowByAnchor.get(anchor);
  if (targetRow && targetRow !== state.rowId) {
    state.rowId = targetRow;
    render();
  }
  requestAnimationFrame(() => {
    const el = document.getElementById(anchor);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.remove("pulse");
    void el.offsetWidth;
    el.classList.add("pulse");
  });
}

function renderCodeLines(lines, nested) {
  const entries = [];
  for (const r of (lines || [])) {
    if (Array.isArray(r)) entries.push({ kind: "line", n: r[0], text: r[1] ?? "", changed: !!r[2] });
    else if (r && typeof r === "object") entries.push({ kind: r.kind || "line", n: r.n, text: r.text ?? "", changed: !!r.changed, context: !!r.context, label: r.label, anchor: r.anchor });
  }
  for (const n of (nested || [])) {
    if (Array.isArray(n)) entries.push({ kind: "fold", n: n[0], end: n[1], block: n[2] });
  }
  entries.sort((a, b) => (a.n || 0) - (b.n || 0) || (a.kind === "line" ? -1 : 1));
  if (!entries.length) return '<div style="padding:8px 12px;color:var(--muted);font-size:12px">(no lines)</div>';
  const rows = entries.map(ln => {
    if (ln.kind === "fold") {
      const label = ln.label || `${shortName(ln.block)} (L${ln.n}-${ln.end})`;
      const targetAnchor = ln.anchor || (ln.block && IDX.anchorByBlock.get(ln.block));
      const target = targetAnchor ? `<a href="#${esc(targetAnchor)}" data-jump="${esc(targetAnchor)}">${esc(label)}</a>` : esc(label);
      return `<tr class="is-fold"><td class="ln">${ln.n ?? ""}</td><td class="mk">…</td><td class="tx">${target}</td></tr>`;
    }
    const cls = ln.changed ? "is-add" : (ln.context ? "is-ctx" : "");
    const mk = ln.changed ? "+" : (ln.context ? "~" : " ");
    return `<tr class="${cls}"><td class="ln">${ln.n ?? ""}</td><td class="mk">${mk}</td><td class="tx">${esc(ln.text)}</td></tr>`;
  }).join("");
  return `<div class="code-scroll"><table class="code-table">${rows}</table></div>`;
}

function renderMiniCodeCard(item, badgeText) {
  return `
    <details class="side-details" id="${esc(item.anchor || "")}">
      <summary>
        <span class="pill">${esc(badgeText)}</span>
        <span>${esc(item.name || shortName(item.id))}</span>
        <span style="margin-left:auto;color:var(--muted);font-size:11px">${esc(item.file || "")}:${item.start ?? ""}-${item.end ?? ""}</span>
      </summary>
      <div class="side-details-body">${renderCodeLines(item.lines, item.nested)}</div>
    </details>`;
}

function renderBlockPair(it, cell) {
  const isSlice = it.kind === "slice" || (it.id && it.id.includes("#"));
  const badge = isSlice ? `<span class="pill accent">slice</span>` : "";

  // 1. Requirements directly explaining THIS block
  const reqIds = Array.isArray(it.required_by) ? it.required_by : [];
  const reqHtml = reqIds.map(rid => {
    const rq = IDX.reqById.get(rid);
    if (!rq) return "";
    const cite = (rq.cites || []).find(c => c.anchor === it.anchor || c.item === it.id);
    const lineNote = cite && cite.lines ? `L${cite.lines}` : "";
    return `
      <div class="req-box">
        <div class="req-head">
          <strong>${esc(rq.id)}</strong>
          ${lineNote ? `<span class="req-lines">(${esc(lineNote)})</span>` : ""}
        </div>
        <div class="req-text">${esc(rq.text)}</div>
      </div>`;
  }).filter(Boolean).join("");

  // 2. Supporting blocks belonging to this block (e.g. helper methods on this class)
  const supList = IDX.supportingByParent.get(it.block || it.id) || [];
  supList.forEach(s => IDX.attachedSupporting.add(s.anchor));
  const supHtml = supList.length ? `
    <div>
      <div class="side-label">Supporting (${supList.length})</div>
      <div style="display:flex;flex-direction:column;gap:6px">
        ${supList.map(s => renderMiniCodeCard(s, "supporting")).join("")}
      </div>
    </div>` : "";

  // 3. Cross-column interfaces & uses called by this block
  const ifaces = IDX.interfacesByCaller.get(it.anchor) || [];
  const uses = Array.isArray(it.uses) ? it.uses : [];
  const edgesHtml = (ifaces.length || uses.length) ? `
    <div>
      <div class="side-label">Calls / Uses (${ifaces.length + uses.length})</div>
      <div class="edge-list">
        ${ifaces.map(e => {
          const target = e.callee_anchor ? `<a href="#${esc(e.callee_anchor)}" data-jump="${esc(e.callee_anchor)}"><code>${esc(shortName(e.callee))}</code></a>` : `<code>${esc(shortName(e.callee))}</code>`;
          return `<div class="edge-item"><span class="pill">${esc((e.kinds || []).join(",") || "call")}</span>${target}${e.lines && e.lines.length ? `<span style="color:var(--muted);font-size:11px">L${esc(e.lines.join(","))}</span>` : ""}</div>`;
        }).join("")}
        ${uses.map(u => {
          const target = u.anchor ? `<a href="#${esc(u.anchor)}" data-jump="${esc(u.anchor)}"><code>${esc(shortName(u.block || u.id))}</code></a>` : `<code>${esc(shortName(u.block || u.id))}</code>`;
          return `<div class="edge-item"><span class="pill">uses</span>${target}</div>`;
        }).join("")}
      </div>
    </div>` : "";

  return `
    <div class="block-pair" id="${esc(it.anchor)}">
      <div class="block-code-col">
        <div class="block-bar">
          ${badge}
          <span class="block-name">${esc(shortName(it.id))}</span>
          <span class="block-loc">${esc(it.file)}:${it.start}-${it.end}</span>
        </div>
        ${renderCodeLines(it.lines, it.nested)}
      </div>
      <div class="block-side-col">
        <div>
          <div class="side-label">Explanation</div>
          ${reqHtml || '<div class="empty">No requirement directly attached to this block.</div>'}
        </div>
        ${supHtml}
        ${edgesHtml}
      </div>
    </div>`;
}

function renderCell(cell) {
  const items = cell.items || [];
  const reqs = cell.requirements || [];
  // Skip empty columns (no blocks and no requirements)
  if (!items.length && !reqs.length) return "";
  // Any requirements in this cell that weren't attached to any item
  const attachedReqs = new Set();
  for (const it of items) (it.required_by || []).forEach(r => attachedReqs.add(r));
  const unattachedReqs = reqs.filter(rq => !attachedReqs.has(rq.id));

  return `
    <section class="col-section" id="${esc(cell.anchor)}">
      <div class="col-header">
        <span class="col-id">${esc(cell.id)}</span>
        <h3>${esc(cell.name)}</h3>
        <span class="col-meta">${items.length} block${items.length === 1 ? "" : "s"}</span>
      </div>
      ${unattachedReqs.length ? `<div style="padding:10px 14px;border:1px solid var(--border);border-top:0;background:var(--panel);display:flex;flex-direction:column;gap:8px">${unattachedReqs.map(rq => `<div class="req-box"><div class="req-head"><strong>${esc(rq.id)}</strong></div><div class="req-text">${esc(rq.text)}</div></div>`).join("")}</div>` : ""}
      ${items.map(it => renderBlockPair(it, cell)).join("")}
    </section>`;
}

function renderApp() {
  IDX.attachedSupporting = new Set();
  const rows = DOC.rows || [];
  const active = rows.find(r => r.id === state.rowId) || rows[0];

  const rail = `
    <aside class="rail">
      <div class="rail-title">Flows (${rows.length})</div>
      ${rows.map(r => {
        const nBlocks = (r.cells || []).reduce((a, c) => a + (c.items || []).length, 0);
        return `
        <div class="row-nav ${active && r.id === active.id ? "active" : ""}" data-row="${esc(r.id)}">
          <div class="row-nav-head">
            <span class="row-nav-id">${esc(r.id)}</span>
            <span>${esc(r.name)}</span>
          </div>
          <div style="margin-top:4px;font-size:11px;color:var(--muted);font-family:var(--mono)">${nBlocks} block${nBlocks === 1 ? "" : "s"}</div>
        </div>`;
      }).join("")}
    </aside>`;

  if (!active) {
    return `<div class="shell">${rail}<main class="workspace"><p class="empty">No functional rows in this document.</p></main></div>`;
  }

  const cellsHtml = (active.cells || []).map(renderCell).join("");

  // Any supporting/unplaced blocks not already attached next to a block
  const leftoverSup = ((DOC.supporting && DOC.supporting.supporting) || []).filter(s => !IDX.attachedSupporting.has(s.anchor));
  const unplaced = (DOC.supporting && DOC.supporting.unplaced) || [];
  const issues = (DOC.open_issues && DOC.open_issues.issues) || [];

  const extras = [];
  if (leftoverSup.length || unplaced.length) {
    extras.push(`
      <div class="extra-section">
        <h3>Other Supporting / Unplaced Blocks (${leftoverSup.length + unplaced.length})</h3>
        <div style="display:flex;flex-direction:column;gap:8px">
          ${leftoverSup.map(s => renderMiniCodeCard(s, "supporting")).join("")}
          ${unplaced.map(u => renderMiniCodeCard(u, "unplaced")).join("")}
        </div>
      </div>`);
  }
  if (issues.length) {
    extras.push(`
      <div class="extra-section">
        <h3>Open Issues (${issues.length})</h3>
        <div style="display:flex;flex-direction:column;gap:8px">
          ${issues.map(i => `<div class="req-box" style="border-left-color:var(--warn)"><div class="req-head" style="color:var(--warn)"><strong>${esc(i.id)}</strong><span>sev ${(i.severity || 0).toFixed(1)}</span><span>${esc(fmtTypes(i.types))}</span></div><div class="req-text">${esc(i.summary)}</div></div>`).join("")}
        </div>
      </div>`);
  }

  return `
    <div class="shell">
      ${rail}
      <main class="workspace">
        <div class="row-banner">
          <h2><span style="color:var(--accent);font-family:var(--mono);margin-right:8px">${esc(active.id)}</span>${esc(active.name)}</h2>
          ${active.overview ? `<p>${esc(active.overview)}</p>` : ""}
        </div>
        ${cellsHtml}
        ${extras.join("")}
      </main>
    </div>`;
}

function renderTopbar() {
  document.getElementById("doc-title").textContent = (DOC && DOC.meta && DOC.meta.title) || "Associations Design Doc";
  const ref = DOC && DOC.meta && (DOC.meta.base || DOC.meta.head) ? `${DOC.meta.base || "?"}..${DOC.meta.head || "?"}` : "";
  const refEl = document.getElementById("doc-ref");
  refEl.textContent = ref;
  refEl.style.display = ref ? "" : "none";

  const stEl = document.getElementById("doc-stats");
  if (DOC && DOC.summary) {
    const s = DOC.summary;
    stEl.textContent = `${s.rows} row${s.rows === 1 ? "" : "s"} · ${s.columns} steps · ${s.changed_blocks} blocks · ${s.requirements} reqs`;
    stEl.style.display = "";
  } else {
    stEl.style.display = "none";
  }
}

let pollTimer = null;
let lastDocVersion = "";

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
      <span class="run-status">${state.running ? "Running stages..." : (state.runError ? "Error: " + esc(state.runError) : esc(state.runSummary || ""))}</span>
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

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const st = await res.json();
    state.running = !!st.running;
    state.runLog = st.log || [];
    state.runError = st.error || null;
    state.runSummary = st.summary || "";
    if (st.running && !pollTimer) pollTimer = setInterval(pollStatus, 1000);
    if (!st.running && pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    if (st.doc_ready && st.doc_version && st.doc_version !== lastDocVersion) {
      lastDocVersion = st.doc_version;
      const dr = await fetch("/doc.json");
      if (dr.ok) {
        DOC = await dr.json();
        rebuildIndexes();
        render();
        return;
      }
    }
    renderRunbar();
  } catch (err) {
    console.error("pollStatus error:", err);
    state.runError = "UI render error: " + String(err && err.message || err);
    renderRunbar();
  }
}

function bindEvents() {
  document.querySelectorAll("[data-row]").forEach(el => el.onclick = () => {
    state.rowId = el.dataset.row;
    render();
  });
  document.querySelectorAll("[data-jump]").forEach(el => el.onclick = (e) => {
    e.preventDefault();
    e.stopPropagation();
    jumpTo(el.dataset.jump);
  });
}

function render() {
  renderTopbar();
  renderRunbar();
  const app = document.getElementById("app");
  if (!DOC) {
    app.innerHTML = '<div style="padding:36px 24px;max-width:720px"><h2 style="margin:0 0 8px">No design doc loaded yet</h2><p class="empty">Enter a git repo path and base/head refs above, then click <strong>Run Pipeline</strong> to generate and explore its ordered rows, code blocks, and side-by-side explanations.</p></div>';
    return;
  }
  app.innerHTML = renderApp();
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
    data = json.dumps(sidecar, ensure_ascii=False).replace("</", "<\\/")
    cfg = json.dumps({"live": live, **(defaults or {})}, ensure_ascii=False).replace("</", "<\\/")
    return _TEMPLATE.replace("__TITLE__", safe_title).replace("__DATA__", data).replace("__CFG__", cfg)
