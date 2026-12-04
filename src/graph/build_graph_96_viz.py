"""Generate a self-contained interactive HTML visualization for both Option 1
(16-region + 96-variable heterogeneous graph) and Option 2 (96x96 variable-level
causal/physical + train-only empirical graph).

Reads:
  - data/processed/hetero_graph_96_v1.json
  - data/processed/variable_causal_graph_96_v1.json
  - outputs/complexity/dataset_complexity_summary.json

Writes:
  - outputs/graph_96/graph_96_explorer.html

Zero third-party dependencies (runs via Python 3.12 stdlib).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

GRAPH_DIR = Path(__file__).resolve().parent
if str(GRAPH_DIR) not in sys.path:
    sys.path.insert(0, str(GRAPH_DIR))

from schema_96 import OUTPUT_GRAPH96_DIR, PROCESSED_DIR, ROOT_DIR  # noqa: E402

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NPPAD 96-Var Graph</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #162033;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #22d3ee;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
    --pink: #f472b6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 13px;
    line-height: 1.45;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .title-block h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }
  .title-block p {
    margin: 2px 0 0;
    font-size: 12px;
    color: var(--muted);
  }
  .tabs {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .tab-btn {
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    padding: 6px 12px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    transition: all 0.15s;
  }
  .tab-btn:hover { border-color: var(--accent); }
  .tab-btn.active {
    background: var(--accent);
    color: #082f49;
    border-color: var(--accent);
  }
  .kpi-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 8px;
    padding: 10px 18px;
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .kpi .k-label { font-size: 11px; color: var(--muted); }
  .kpi .k-val { font-size: 17px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi .k-sub { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px 16px;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .ctrl-group {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--muted);
  }
  select, input[type="text"] {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
  }
  label.chk {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    cursor: pointer;
    color: var(--text);
    font-size: 12px;
  }
  label.chk input { accent-color: var(--accent); }
  .main-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.65fr) minmax(320px, 0.95fr);
    gap: 12px;
    padding: 12px 18px 18px;
    align-items: start;
  }
  @media (max-width: 1024px) {
    .main-grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .card-hd {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 9px 12px;
    border-bottom: 1px solid var(--border);
    background: var(--panel-2);
    font-weight: 600;
    font-size: 13px;
  }
  .card-bd { padding: 10px 12px; }
  .svg-wrap {
    width: 100%;
    overflow: auto;
    background: #0b1220;
  }
  svg#graph-svg {
    display: block;
    width: 100%;
    min-width: 720px;
    height: auto;
    user-select: none;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    padding: 8px 12px;
    border-top: 1px solid var(--border);
    background: var(--panel-2);
    font-size: 11.5px;
    color: var(--muted);
  }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .inspector {
    display: flex;
    flex-direction: column;
    gap: 10px;
    max-height: 760px;
    overflow-y: auto;
  }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid transparent;
  }
  .b-safe { background: rgba(52,211,153,0.14); color: var(--green); border-color: rgba(52,211,153,0.35); }
  .b-leak { background: rgba(248,113,113,0.16); color: var(--red); border-color: rgba(248,113,113,0.4); }
  .b-s1 { background: rgba(56,189,248,0.15); color: var(--accent); border-color: rgba(56,189,248,0.4); }
  .b-const { background: rgba(148,163,184,0.14); color: var(--muted); border-color: rgba(148,163,184,0.3); }
  .b-warn { background: rgba(251,191,36,0.14); color: var(--amber); border-color: rgba(251,191,36,0.35); }
  .chip-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
  }
  .var-chip {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11.5px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: border-color 0.12s;
  }
  .var-chip:hover, .var-chip.active { border-color: var(--accent); background: #13253f; }
  .var-chip.leak { border-color: rgba(248,113,113,0.5); }
  .edge-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-top: 6px;
  }
  .edge-row {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11.5px;
    cursor: pointer;
  }
  .edge-row:hover { border-color: var(--accent); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .muted { color: var(--muted); }
  .hidden { display: none !important; }
  .table-wrap {
    max-height: 600px;
    overflow: auto;
    border-top: 1px solid var(--border);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  th, td {
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    white-space: nowrap;
  }
  th {
    position: sticky;
    top: 0;
    background: var(--panel-2);
    color: var(--muted);
    font-weight: 600;
    z-index: 1;
  }
  tr:hover td { background: rgba(56,189,248,0.08); cursor: pointer; }
  .matrix-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 12px;
    gap: 8px;
  }
  canvas#matrix-canvas {
    border: 1px solid var(--border);
    background: #0b1220;
    max-width: 100%;
    cursor: crosshair;
  }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>NPPAD 96 粒度双形态物理图谱浏览器</h1>
    <p>PCTRAN PWR 3-Loop 18 物理区域节点 · 96 运行变量 · Option 1 分层异构图 &amp; Option 2 96×96 变量因果图</p>
  </div>
  <div class="tabs">
    <button class="tab-btn active" data-view="option1">Option 1 · 分层异构图 (18+96)</button>
    <button class="tab-btn" data-view="option2">Option 2 · 96×96 变量因果图</button>
    <button class="tab-btn" data-view="matrix">96×96 邻接矩阵与全量变量表</button>
  </div>
</header>

<section class="kpi-bar" id="kpi-bar"></section>

<section class="controls" id="controls-bar">
  <div class="ctrl-group">
    <span>事故工况叠加:</span>
    <select id="accident-select"></select>
  </div>
  <div class="ctrl-group">
    <span>窗口:</span>
    <select id="window-select">
      <option value="early">早窗 60s (early_60s_rate)</option>
      <option value="full">全时程 (full_rate)</option>
    </select>
  </div>
  <label class="chk"><input type="checkbox" id="chk-safe-only" checked /> 仅显示安全非泄漏 (89/139)</label>
  <label class="chk opt2-only hidden"><input type="checkbox" id="chk-intra" checked /> 区域内机理边</label>
  <label class="chk opt2-only hidden"><input type="checkbox" id="chk-cross" checked /> 跨区域传输边</label>
  <label class="chk"><input type="checkbox" id="chk-sym" /> A/B 对称配对边 (13对)</label>
  <label class="chk opt2-only hidden"><input type="checkbox" id="chk-emp" /> 训练集强相关边 (|r|≥0.70, 652)</label>
  <div class="ctrl-group">
    <span>搜索节点/变量:</span>
    <input id="search-input" type="text" placeholder="如 PSGA, TAVG, SG_A..." />
  </div>
</section>

<div id="graph-view" class="main-grid">
  <div class="card">
    <div class="card-hd">
      <span id="canvas-title">Option 1：18 物理区域节点 + 96 变量归属与对称结构</span>
      <span id="canvas-subtitle" class="muted" style="font-weight:400;font-size:12px;">点击任意物理节点或变量查看 1-hop 邻域与详情</span>
    </div>
    <div class="svg-wrap">
      <svg id="graph-svg" viewBox="0 0 1000 660"></svg>
    </div>
    <div class="legend" id="legend-bar"></div>
  </div>

  <div class="card">
    <div class="card-hd">
      <span id="insp-title">节点 / 变量详情</span>
      <button id="reset-sel-btn" class="tab-btn" style="padding:2px 8px;font-size:11px;">重置选择</button>
    </div>
    <div class="card-bd inspector" id="inspector-body"></div>
  </div>
</div>

<div id="matrix-view" class="main-grid hidden">
  <div class="card">
    <div class="card-hd">
      <span>96×96 邻接矩阵总览 (按 18 物理区域聚类排序)</span>
      <select id="matrix-layer">
        <option value="phys_safe">安全非泄漏物理机理边</option>
        <option value="phys_all">全量物理机理边</option>
        <option value="sym">A/B 对称配对边 (26)</option>
        <option value="hybrid">物理边 + 训练集经验权重 (Safe)</option>
      </select>
    </div>
    <div class="matrix-wrap">
      <canvas id="matrix-canvas" width="576" height="576"></canvas>
      <div id="matrix-hover" class="mono muted" style="font-size:12px;">悬停矩阵格子查看变量对 (row → col)</div>
    </div>
  </div>

  <div class="card">
    <div class="card-hd">
      <span>全量 96 个运行变量清单</span>
      <span id="table-count" class="muted" style="font-weight:400;font-size:12px;">96 条</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th><th>变量</th><th>物理节点</th><th>槽位</th><th>单位</th><th>度数(入/出)</th><th>Stage 1 角色</th>
          </tr>
        </thead>
        <tbody id="var-table-body"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DATA = __EMBEDDED_DATA__;

const HETERO = DATA.hetero;
const CAUSAL = DATA.causal;
const COMPLEXITY = DATA.complexity;

const REGIONS = HETERO.node_types.physical_region;
const VARS = CAUSAL.nodes;
const REGION_BY_ID = Object.fromEntries(REGIONS.map(r => [r.id, r]));
const VAR_BY_ID = Object.fromEntries(VARS.map(v => [v.id, v]));

const SUBSYSTEM_COLORS = {
  primary: "#38bdf8",
  secondary: "#34d399",
  safety: "#fbbf24",
  containment: "#a78bfa",
  radiation: "#f472b6",
};
const EDGE_COLORS = {
  primary_coolant: "#38bdf8",
  heat_transfer: "#fb923c",
  pressure_coupling: "#c084fc",
  secondary_steam: "#34d399",
  secondary_fw: "#2dd4bf",
  safety_aux: "#fbbf24",
  release_rad: "#f87171",
  intra_region_mechanism: "#38bdf8",
  cross_region_transport: "#fb923c",
  symmetric_ab_pair: "#f472b6",
  empirical_train: "#94a3b8",
};

let state = {
  view: "option1",
  selectedRegion: "SG_A",
  selectedVar: null,
  accident: "SGATR",
  windowMode: "early",
  safeOnly: true,
  showIntra: true,
  showCross: true,
  showSym: false,
  showEmp: false,
  search: "",
};

// Precompute 96-var cluster coordinates around 16 region centers for Option 2 SVG
const VAR_POS = {};
(function computeVarPositions() {
  const byReg = {};
  REGIONS.forEach(r => byReg[r.id] = []);
  VARS.forEach(v => byReg[v.parent_region].push(v));
  REGIONS.forEach(r => {
    const list = byReg[r.id];
    const n = list.length;
    const cx = r.x;
    const cy = r.y;
    const rad = n === 1 ? 0 : (n <= 4 ? 34 : (n <= 9 ? 50 : 72));
    list.forEach((v, idx) => {
      if (n === 1) {
        VAR_POS[v.id] = { x: cx, y: cy };
      } else {
        const ang = (2 * Math.PI * idx) / n - Math.PI / 2;
        const ring = (n > 14 && idx % 2 === 1) ? rad * 0.62 : rad;
        VAR_POS[v.id] = {
          x: Math.max(28, Math.min(972, cx + ring * Math.cos(ang))),
          y: Math.max(24, Math.min(636, cy + ring * Math.sin(ang))),
        };
      }
    });
  });
})();

function initControls() {
  const accSel = document.getElementById("accident-select");
  const classes = Object.keys(COMPLEXITY.classes).sort();
  accSel.innerHTML = `<option value="NONE">无叠加（纯拓扑结构）</option>` +
    classes.map(c => {
      const info = COMPLEXITY.classes[c];
      return `<option value="${c}" ${c === state.accident ? "selected" : ""}>${c} · ${info.zh_name} (n=${info.n_trajectories})</option>`;
    }).join("");

  accSel.addEventListener("change", e => { state.accident = e.target.value; renderAll(); });
  document.getElementById("window-select").addEventListener("change", e => { state.windowMode = e.target.value; renderAll(); });
  document.getElementById("chk-safe-only").addEventListener("change", e => { state.safeOnly = e.target.checked; renderAll(); });
  document.getElementById("chk-intra").addEventListener("change", e => { state.showIntra = e.target.checked; renderAll(); });
  document.getElementById("chk-cross").addEventListener("change", e => { state.showCross = e.target.checked; renderAll(); });
  document.getElementById("chk-sym").addEventListener("change", e => { state.showSym = e.target.checked; renderAll(); });
  document.getElementById("chk-emp").addEventListener("change", e => { state.showEmp = e.target.checked; renderAll(); });
  document.getElementById("search-input").addEventListener("input", e => {
    state.search = e.target.value.trim().toUpperCase();
    if (state.search) {
      if (REGION_BY_ID[state.search]) { state.selectedRegion = state.search; state.selectedVar = null; }
      else if (VAR_BY_ID[state.search]) { state.selectedVar = state.search; state.selectedRegion = VAR_BY_ID[state.search].parent_region; }
    }
    renderAll();
  });
  document.getElementById("reset-sel-btn").addEventListener("click", () => {
    state.selectedRegion = null;
    state.selectedVar = null;
    document.getElementById("search-input").value = "";
    state.search = "";
    renderAll();
  });
  document.querySelectorAll(".tab-btn[data-view]").forEach(btn => {
    btn.addEventListener("click", () => {
      state.view = btn.dataset.view;
      document.querySelectorAll(".tab-btn[data-view]").forEach(b => b.classList.toggle("active", b === btn));
      renderAll();
    });
  });
  document.getElementById("matrix-layer").addEventListener("change", renderMatrix);
}

function renderKPIs() {
  const h = HETERO.summary;
  const c = CAUSAL.summary;
  const items = [
    { label: "Option 1 节点总规模", val: `${h.n_physical_regions} + ${h.n_operational_variables}`, sub: "18 物理区域 + 96 运行变量" },
    { label: "Option 1 有向边", val: h.n_total_directed_edges, sub: `${h.n_physical_transfer_edges} 物理 + ${h.n_belongs_to_edges}×2 隶属 + ${h.n_symmetric_pair_directed_edges} 对称` },
    { label: "Option 2 机理边 (全量/安全)", val: `${c.n_physical_mechanism_edges_total} / ${c.n_safe_physical_mechanism_edges}`, sub: `${c.n_intra_region_edges} 区域内 + ${c.n_cross_region_edges} 跨区域` },
    { label: "图连通性与孤立节点", val: `${c.full_physical_connected_components} 连通 / ${c.full_physical_isolated_nodes} 孤立`, sub: `安全 89 子图亦为 ${c.safe_physical_connected_components} 连通 0 孤立` },
    { label: "训练集强相关边 (|r|≥0.70)", val: c.n_empirical_train_edges, sub: "严格仅用 Stage 1 train 126 条轨迹" },
    { label: "防泄漏与 Stage 1 白名单", val: `${h.n_safe_non_leak_variables} 安全 / ${h.n_stage1_allowed_variables} 白名单`, sub: `排除 ${h.n_direct_leak_variables} 个直接破口泄漏量` },
  ];
  document.getElementById("kpi-bar").innerHTML = items.map(it =>
    `<div class="kpi"><div class="k-label">${it.label}</div><div class="k-val">${it.val}</div><div class="k-sub">${it.sub}</div></div>`
  ).join("");
}

function getRegionActivation(rid) {
  if (state.accident === "NONE" || !COMPLEXITY.classes[state.accident]) return null;
  const prof = COMPLEXITY.classes[state.accident].node_profiles[rid];
  if (!prof) return null;
  return state.windowMode === "early" ? prof.early_60s_rate : prof.full_rate;
}

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== null) el.textContent = text;
  return el;
}

function renderOption1SVG(svg) {
  document.getElementById("canvas-title").textContent = "Option 1：18 物理区域节点 + 96 变量归属拓扑";
  const defs = svgEl("defs");
  Object.entries(EDGE_COLORS).forEach(([k, col]) => {
    const m = svgEl("marker", { id: `arr-${k}`, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
    m.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: col }));
    defs.appendChild(m);
  });
  svg.appendChild(defs);

  // Edges
  HETERO.edge_types.physical_region__physical_transfer__physical_region.forEach(e => {
    const s = REGION_BY_ID[e.source];
    const t = REGION_BY_ID[e.target];
    const dx = t.x - s.x, dy = t.y - s.y;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    const x1 = s.x + ux * 42, y1 = s.y + uy * 26;
    const x2 = t.x - ux * 42, y2 = t.y - uy * 26;
    const isHit = state.selectedRegion && (e.source === state.selectedRegion || e.target === state.selectedRegion);
    const dim = state.selectedRegion && !isHit;
    const col = EDGE_COLORS[e.physical_type] || "#64748b";
    svg.appendChild(svgEl("line", {
      x1, y1, x2, y2,
      stroke: col,
      "stroke-width": isHit ? 2.8 : 1.6,
      "stroke-opacity": dim ? 0.2 : 0.85,
      "marker-end": `url(#arr-${e.physical_type})`,
    }));
  });

  // Optional symmetric region hint lines when chk-sym is checked
  if (state.showSym) {
    [["SG_A","SG_B"],["HL_A","HL_B"],["CL_A","CL_B"],["ST_A","ST_B"],["FW_A","FW_B"]].forEach(([a,b]) => {
      const ra = REGION_BY_ID[a], rb = REGION_BY_ID[b];
      svg.appendChild(svgEl("line", {
        x1: ra.x, y1: ra.y, x2: rb.x, y2: rb.y,
        stroke: EDGE_COLORS.symmetric_ab_pair,
        "stroke-width": 1.4,
        "stroke-dasharray": "5,4",
        "stroke-opacity": 0.65,
      }));
    });
  }

  // Physical region nodes
  REGIONS.forEach(r => {
    const act = getRegionActivation(r.id);
    const isSel = state.selectedRegion === r.id;
    const isSearch = state.search && (r.id.includes(state.search) || r.variables.some(v => v.includes(state.search)));
    const baseCol = SUBSYSTEM_COLORS[r.subsystem] || "#94a3b8";
    const g = svgEl("g", { style: "cursor:pointer" });
    g.addEventListener("click", () => {
      state.selectedRegion = r.id;
      state.selectedVar = null;
      renderAll();
    });

    const nSafe = r.n_safe_non_leak_variables;
    const nShow = state.safeOnly ? nSafe : r.n_variables;
    const fill = act === null ? "#162033" : (act >= 0.5 ? "rgba(248,113,113,0.22)" : "#162033");
    const strokeCol = isSel ? "#ffffff" : (isSearch ? "#fbbf24" : (act !== null && act >= 0.5 ? "#f87171" : baseCol));

    g.appendChild(svgEl("rect", {
      x: r.x - 58, y: r.y - 26, width: 116, height: 52, rx: 10,
      fill, stroke: strokeCol, "stroke-width": isSel || isSearch ? 2.8 : 1.7,
    }));
    g.appendChild(svgEl("text", {
      x: r.x, y: r.y - 6, "text-anchor": "middle", fill: "#f8fafc",
      "font-size": 12, "font-weight": 700,
    }, r.id));
    g.appendChild(svgEl("text", {
      x: r.x, y: r.y + 10, "text-anchor": "middle", fill: "#cbd5e1", "font-size": 11,
    }, r.label.slice(0, 10)));
    const badgeTxt = act === null ? `${nShow} 变量` : `${nShow}v · ${(act * 100).toFixed(0)}%`;
    g.appendChild(svgEl("text", {
      x: r.x, y: r.y + 22, "text-anchor": "middle",
      fill: act !== null && act >= 0.5 ? "#fca5a5" : baseCol, "font-size": 10.5, "font-weight": 600,
    }, badgeTxt));
    svg.appendChild(g);
  });
}

function renderOption2SVG(svg) {
  document.getElementById("canvas-title").textContent = "Option 2：96×96 纯变量级因果/物理关联图 (按 18 物理区域聚类)";
  const defs = svgEl("defs");
  ["intra_region_mechanism", "cross_region_transport", "symmetric_ab_pair", "empirical_train"].forEach(k => {
    const col = EDGE_COLORS[k];
    const m = svgEl("marker", { id: `v-arr-${k}`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 4.5, markerHeight: 4.5, orient: "auto-start-reverse" });
    m.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: col }));
    defs.appendChild(m);
  });
  svg.appendChild(defs);

  // Subtle region hulls
  REGIONS.forEach(r => {
    const rad = r.n_variables === 1 ? 24 : (r.n_variables <= 4 ? 48 : (r.n_variables <= 9 ? 65 : 88));
    svg.appendChild(svgEl("circle", {
      cx: r.x, cy: r.y, r: rad,
      fill: "rgba(30,41,59,0.42)",
      stroke: SUBSYSTEM_COLORS[r.subsystem] || "#475569",
      "stroke-opacity": 0.28,
      "stroke-dasharray": "4,3",
    }));
    svg.appendChild(svgEl("text", {
      x: r.x, y: r.y - rad - 4, "text-anchor": "middle",
      fill: "#64748b", "font-size": 11, "font-weight": 700,
    }, r.id));
  });

  const focusVar = state.selectedVar;
  const activeNeighborSet = new Set();
  if (focusVar) activeNeighborSet.add(focusVar);

  const drawEdgeList = (edges, layerKey, directed) => {
    edges.forEach(e => {
      if (state.safeOnly && !e.safe_non_leak) return;
      const p1 = VAR_POS[e.source], p2 = VAR_POS[e.target];
      if (!p1 || !p2) return;
      const isHit = focusVar && (e.source === focusVar || e.target === focusVar);
      if (isHit) { activeNeighborSet.add(e.source); activeNeighborSet.add(e.target); }
      const dim = focusVar && !isHit;
      const col = EDGE_COLORS[layerKey];
      const attrs = {
        x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y,
        stroke: col,
        "stroke-width": isHit ? 2.1 : (layerKey === "empirical_train" ? 0.7 : 1.05),
        "stroke-opacity": dim ? 0.06 : (isHit ? 0.95 : (layerKey === "empirical_train" ? 0.22 : 0.48)),
      };
      if (directed && (!dim || isHit)) attrs["marker-end"] = `url(#v-arr-${layerKey})`;
      if (layerKey === "symmetric_ab_pair") attrs["stroke-dasharray"] = "4,3";
      svg.appendChild(svgEl("line", attrs));
    });
  };

  if (state.showEmp) drawEdgeList(CAUSAL.edge_layers.empirical_train_sgtr_main_window.edges, "empirical_train", false);
  if (state.showIntra) drawEdgeList(CAUSAL.edge_layers.intra_region_mechanism, "intra_region_mechanism", true);
  if (state.showCross) drawEdgeList(CAUSAL.edge_layers.cross_region_transport, "cross_region_transport", true);
  if (state.showSym) drawEdgeList(CAUSAL.edge_layers.symmetric_ab_pair.filter(e => e.source < e.target), "symmetric_ab_pair", false);

  // Variable nodes
  VARS.forEach(v => {
    if (state.safeOnly && !v.safe_non_leak) return;
    const p = VAR_POS[v.id];
    const isSel = state.selectedVar === v.id;
    const isNbr = focusVar && activeNeighborSet.has(v.id);
    const isReg = !focusVar && state.selectedRegion === v.parent_region;
    const isSearch = state.search && v.id.includes(state.search);
    const dim = focusVar && !isNbr;
    const r = isSel ? 9.5 : (v.allowed_in_stage1_model ? 6.8 : 5.2);
    const fill = !v.safe_non_leak ? "#f87171" : (v.allowed_in_stage1_model ? "#38bdf8" : (SUBSYSTEM_COLORS[v.subsystem] || "#94a3b8"));

    const g = svgEl("g", { style: "cursor:pointer", opacity: dim ? 0.2 : 1 });
    g.addEventListener("click", () => {
      state.selectedVar = v.id;
      state.selectedRegion = v.parent_region;
      renderAll();
    });
    g.appendChild(svgEl("circle", {
      cx: p.x, cy: p.y, r,
      fill,
      stroke: isSel || isSearch ? "#ffffff" : "#0f172a",
      "stroke-width": isSel || isSearch ? 2.2 : 1,
    }));
    if (isSel || isNbr || isReg || isSearch || v.allowed_in_stage1_model) {
      g.appendChild(svgEl("text", {
        x: p.x, y: p.y - r - 3, "text-anchor": "middle",
        fill: isSel ? "#ffffff" : "#e2e8f0",
        "font-size": isSel ? 11.5 : 9.8,
        "font-weight": isSel ? 700 : 500,
      }, v.id));
    }
    svg.appendChild(g);
  });
}

function renderLegend() {
  const bar = document.getElementById("legend-bar");
  const items = state.view === "option1"
    ? [
        ["#38bdf8", "一回路冷却剂/热段/冷段"],
        ["#fb923c", "一二回路换热 (HL→SG)"],
        ["#c084fc", "压力/水位耦合 (PRZR)"],
        ["#34d399", "二回路主蒸汽"],
        ["#2dd4bf", "二回路主给水"],
        ["#fbbf24", "化容/安注/余排"],
        ["#f87171", "破口/安全壳/辐射释放"],
      ]
    : [
        ["#38bdf8", "区域内方程边 / Stage 1 白名单节点"],
        ["#fb923c", "跨区域传输边"],
        ["#f472b6", "A/B 对称配对边"],
        ["#94a3b8", "训练集经验关联 (|r|≥0.70)"],
        ["#f87171", "直接泄漏禁用变量 (7)"],
      ];
  bar.innerHTML = items.map(([c, t]) => `<span class="leg-item"><span class="swatch" style="background:${c}"></span>${t}</span>`).join("");
}

function renderInspector() {
  const el = document.getElementById("inspector-body");
  if (state.selectedVar && VAR_BY_ID[state.selectedVar]) {
    const v = VAR_BY_ID[state.selectedVar];
    document.getElementById("insp-title").textContent = `变量详情 · ${v.id}`;
    const inEdges = [
      ...CAUSAL.edge_layers.intra_region_mechanism,
      ...CAUSAL.edge_layers.cross_region_transport,
    ].filter(e => e.target === v.id);
    const outEdges = [
      ...CAUSAL.edge_layers.intra_region_mechanism,
      ...CAUSAL.edge_layers.cross_region_transport,
    ].filter(e => e.source === v.id);
    const empEdges = CAUSAL.edge_layers.empirical_train_sgtr_main_window.edges
      .filter(e => e.source === v.id || e.target === v.id)
      .slice(0, 8);

    const badges = [
      v.safe_non_leak ? `<span class="badge b-safe">安全非泄漏</span>` : `<span class="badge b-leak">直接泄漏禁用</span>`,
      v.allowed_in_stage1_model ? `<span class="badge b-s1">Stage 1 白名单</span>` : `<span class="badge b-const">${v.audit_role}</span>`,
      v.varies_in_sgtr_main_window ? `<span class="badge b-warn">SGTR 主窗动态</span>` : `<span class="badge b-const">SGTR 主窗恒定</span>`,
    ].join(" ");

    const symHtml = v.symmetric_ab_pair
      ? `<div class="muted" style="margin-top:6px;">A/B 对称配对：<span class="mono" style="color:var(--pink);cursor:pointer;" onclick="selectVar('${v.symmetric_ab_pair.partner}')">${v.symmetric_ab_pair.partner}</span> (${v.symmetric_ab_pair.partner_node}, 尺度 ${v.symmetric_ab_pair.scale_self} : ${v.symmetric_ab_pair.scale_partner}, ${v.symmetric_ab_pair.symmetry_kind})</div>`
      : "";

    el.innerHTML = `
      <div>
        <div style="font-size:16px;font-weight:700;" class="mono">${v.id} <span class="muted" style="font-size:12px;font-weight:400;">(${v.unit})</span></div>
        <div style="margin-top:3px;">${v.description}</div>
        <div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:5px;">${badges}</div>
        <div class="muted" style="margin-top:6px;">所属物理节点：<span class="mono" style="color:var(--accent);cursor:pointer;" onclick="selectRegion('${v.parent_region}')">${v.parent_region}</span> · 物理槽位：<span class="mono">${v.slot}</span> · 环路折算因子：${v.loop_scale_divisor}</div>
        ${symHtml}
      </div>
      <div>
        <div style="font-weight:600;">上游因果输入边 (${inEdges.length})</div>
        <div class="edge-list">${inEdges.length ? inEdges.map(e => `<div class="edge-row" onclick="selectVar('${e.source}')"><span class="mono" style="color:var(--accent)">${e.source}</span> → <span class="mono">${e.target}</span> <span class="muted">[${e.mechanism_type}]</span><div class="muted">${e.description}${e.train_sgtr_pearson_r !== null ? ` · train r=${e.train_sgtr_pearson_r}` : ""}</div></div>`).join("") : `<div class="muted">无上游输入边</div>`}</div>
      </div>
      <div>
        <div style="font-weight:600;">下游因果输出边 (${outEdges.length})</div>
        <div class="edge-list">${outEdges.length ? outEdges.map(e => `<div class="edge-row" onclick="selectVar('${e.target}')"><span class="mono">${e.source}</span> → <span class="mono" style="color:var(--accent-2)">${e.target}</span> <span class="muted">[${e.mechanism_type}]</span><div class="muted">${e.description}${e.train_sgtr_pearson_r !== null ? ` · train r=${e.train_sgtr_pearson_r}` : ""}</div></div>`).join("") : `<div class="muted">无下游输出边</div>`}</div>
      </div>
      <div>
        <div style="font-weight:600;">Stage 1 训练集强相关邻居 (Top ${empEdges.length})</div>
        <div class="edge-list">${empEdges.length ? empEdges.map(e => {
          const other = e.source === v.id ? e.target : e.source;
          return `<div class="edge-row" onclick="selectVar('${other}')"><span class="mono">${v.id} ↔ ${other}</span> · <span class="mono" style="color:var(--amber)">r=${e.pearson_r}</span> <span class="muted">(lag1=${e.lag1_r_forward})</span></div>`;
        }).join("") : `<div class="muted">在 SGTR 训练集主窗恒定或无 |r|≥0.70 邻居</div>`}</div>
      </div>
    `;
    return;
  }

  if (state.selectedRegion && REGION_BY_ID[state.selectedRegion]) {
    const r = REGION_BY_ID[state.selectedRegion];
    document.getElementById("insp-title").textContent = `物理区域详情 · ${r.id}`;
    const act = getRegionActivation(r.id);
    const prof = (state.accident !== "NONE" && COMPLEXITY.classes[state.accident])
      ? COMPLEXITY.classes[state.accident].node_profiles[r.id]
      : null;
    const chips = r.variables
      .map(vid => VAR_BY_ID[vid])
      .filter(v => !state.safeOnly || v.safe_non_leak)
      .map(v => `<div class="var-chip ${v.safe_non_leak ? "" : "leak"}" onclick="selectVar('${v.id}')"><span class="mono" style="font-weight:700;color:${v.allowed_in_stage1_model ? "var(--accent)" : (v.safe_non_leak ? "var(--text)" : "var(--red)")}">${v.id}</span><span class="muted">${v.slot}</span></div>`)
      .join("");
    const regEdges = HETERO.edge_types.physical_region__physical_transfer__physical_region
      .filter(e => e.source === r.id || e.target === r.id);

    el.innerHTML = `
      <div>
        <div style="font-size:16px;font-weight:700;">${r.id} · ${r.label}</div>
        <div class="muted">${r.label_en} · 子系统: ${r.subsystem} · 侧别: ${r.side} · 构型: ${r.lump_factor}</div>
        <div style="margin-top:6px;">${r.desc}</div>
        ${prof ? `<div style="margin-top:6px;" class="badge b-warn">${state.accident}: 早窗激活 ${(prof.early_60s_rate*100).toFixed(1)}% · 全窗 ${(prof.full_rate*100).toFixed(1)}% · 中位首次异常 ${prof.median_first_anom_s ?? "—"} s</div>` : ""}
      </div>
      <div>
        <div style="font-weight:600;">下属运行变量 (${r.n_variables} 总 / ${r.n_safe_non_leak_variables} 安全)</div>
        <div class="chip-grid">${chips}</div>
      </div>
      <div>
        <div style="font-weight:600;">物理邻接边 (${regEdges.length})</div>
        <div class="edge-list">${regEdges.map(e => `<div class="edge-row" onclick="selectRegion('${e.source === r.id ? e.target : e.source}')"><span class="mono">${e.source} → ${e.target}</span> <span class="muted">(${e.label})</span></div>`).join("")}</div>
      </div>
    `;
    return;
  }

  document.getElementById("insp-title").textContent = "图谱总览说明";
  el.innerHTML = `
    <div class="muted">
      <p>点击左侧画布中的<b>任意物理节点</b>或<b>变量圆点</b>，即可检查：</p>
      <ul>
        <li><b>Option 1</b>：16 个物理区域控制体与 96 个下属变量的一对一归属关系及 A/B 对称通道；</li>
        <li><b>Option 2</b>：每个变量在区域内物理方程和跨区域传输路径中的上下游因果邻域，以及 Stage 1 训练集上的实证相关性。</li>
      </ul>
    </div>
  `;
}

// Cluster-ordered variable indices for block-diagonal 96x96 matrix display
const MATRIX_ORDER = [];
REGIONS.forEach(r => {
  r.variables.forEach(vid => MATRIX_ORDER.push(VAR_BY_ID[vid].var_index));
});

function renderMatrix() {
  const canvas = document.getElementById("matrix-canvas");
  const ctx = canvas.getContext("2d");
  const mode = document.getElementById("matrix-layer").value;
  const mat = mode === "phys_safe"
    ? CAUSAL.adjacency_96x96.physical_safe_non_leak_directed
    : mode === "phys_all"
    ? CAUSAL.adjacency_96x96.physical_directed
    : mode === "sym"
    ? CAUSAL.adjacency_96x96.symmetric_ab_pair
    : CAUSAL.adjacency_96x96.hybrid_physical_plus_train_empirical;

  const cell = 6; // 96 * 6 = 576
  ctx.fillStyle = "#0b1220";
  ctx.fillRect(0, 0, 576, 576);

  for (let ri = 0; ri < 96; ri++) {
    const i = MATRIX_ORDER[ri];
    for (let ci = 0; ci < 96; ci++) {
      const j = MATRIX_ORDER[ci];
      const w = mat[i][j];
      if (!w) continue;
      if (mode === "sym") ctx.fillStyle = "#f472b6";
      else if (mode === "hybrid") ctx.fillStyle = `rgba(56, 189, 248, ${Math.min(1, 0.25 + 0.75 * w)})`;
      else ctx.fillStyle = VARS[i].parent_region === VARS[j].parent_region ? "#38bdf8" : "#fb923c";
      ctx.fillRect(ci * cell, ri * cell, cell - 0.5, cell - 0.5);
    }
  }

  // Draw region boundaries
  let offset = 0;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.32)";
  ctx.lineWidth = 1;
  REGIONS.forEach(r => {
    offset += r.n_variables;
    const p = offset * cell;
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, 576); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(576, p); ctx.stroke();
  });

  canvas.onmousemove = ev => {
    const rect = canvas.getBoundingClientRect();
    const cx = Math.floor(((ev.clientX - rect.left) / rect.width) * 96);
    const cy = Math.floor(((ev.clientY - rect.top) / rect.height) * 96);
    if (cx >= 0 && cx < 96 && cy >= 0 && cy < 96) {
      const i = MATRIX_ORDER[cy];
      const j = MATRIX_ORDER[cx];
      const val = mat[i][j];
      document.getElementById("matrix-hover").textContent =
        `${VARS[i].id} (${VARS[i].parent_region}) → ${VARS[j].id} (${VARS[j].parent_region}) | weight = ${val}`;
    }
  };
}

function renderTable() {
  const list = VARS.filter(v => {
    if (state.safeOnly && !v.safe_non_leak) return false;
    if (state.search) {
      return v.id.includes(state.search) || v.parent_region.includes(state.search) || v.slot.includes(state.search);
    }
    return true;
  });
  document.getElementById("table-count").textContent = `${list.length} / 96 条`;
  document.getElementById("var-table-body").innerHTML = list.map(v => `
    <tr onclick="jumpToVar('${v.id}')">
      <td class="muted">${v.var_index + 1}</td>
      <td class="mono" style="font-weight:700;color:${v.safe_non_leak ? (v.allowed_in_stage1_model ? "var(--accent)" : "var(--text)") : "var(--red)"}">${v.id}</td>
      <td class="mono">${v.parent_region}</td>
      <td>${v.slot}</td>
      <td class="muted">${v.unit}</td>
      <td class="mono">${v.physical_total_degree} (${v.physical_in_degree}/${v.physical_out_degree})</td>
      <td><span class="badge ${v.allowed_in_stage1_model ? "b-s1" : (v.safe_non_leak ? "b-const" : "b-leak")}">${v.audit_role}</span></td>
    </tr>
  `).join("");
}

window.selectRegion = rid => { state.selectedRegion = rid; state.selectedVar = null; renderAll(); };
window.selectVar = vid => { state.selectedVar = vid; state.selectedRegion = VAR_BY_ID[vid].parent_region; renderAll(); };
window.jumpToVar = vid => {
  state.view = "option2";
  state.selectedVar = vid;
  state.selectedRegion = VAR_BY_ID[vid].parent_region;
  document.querySelectorAll(".tab-btn[data-view]").forEach(b => b.classList.toggle("active", b.dataset.view === "option2"));
  renderAll();
};

function renderAll() {
  const isMatrix = state.view === "matrix";
  document.getElementById("graph-view").classList.toggle("hidden", isMatrix);
  document.getElementById("matrix-view").classList.toggle("hidden", !isMatrix);
  document.querySelectorAll(".opt2-only").forEach(el => el.classList.toggle("hidden", state.view !== "option2"));

  if (!isMatrix) {
    const svg = document.getElementById("graph-svg");
    svg.innerHTML = "";
    if (state.view === "option1") renderOption1SVG(svg);
    else renderOption2SVG(svg);
    renderLegend();
    renderInspector();
  } else {
    renderMatrix();
    renderTable();
  }
}

initControls();
renderKPIs();
renderAll();
</script>
</body>
</html>
"""


def main() -> None:
    OUTPUT_GRAPH96_DIR.mkdir(parents=True, exist_ok=True)
    hetero = json.loads((PROCESSED_DIR / "hetero_graph_96_v1.json").read_text(encoding="utf-8"))
    causal = json.loads((PROCESSED_DIR / "variable_causal_graph_96_v1.json").read_text(encoding="utf-8"))
    complexity = json.loads((ROOT_DIR / "outputs" / "complexity" / "dataset_complexity_summary.json").read_text(encoding="utf-8"))

    # Keep only the compact fields needed for visualization to keep HTML nimble
    compact_complexity = {
        "classes": {
            cls: {
                "zh_name": info["zh_name"],
                "n_trajectories": info["n_trajectories"],
                "node_profiles": info["node_profiles"],
            }
            for cls, info in complexity["classes"].items()
        }
    }
    compact_causal = {
        "summary": causal["summary"],
        "nodes": causal["nodes"],
        "edge_layers": causal["edge_layers"],
        "adjacency_96x96": causal["adjacency_96x96"],
    }
    compact_hetero = {
        "summary": hetero["summary"],
        "node_types": hetero["node_types"],
        "edge_types": {
            "physical_region__physical_transfer__physical_region": hetero["edge_types"][
                "physical_region__physical_transfer__physical_region"
            ]
        },
    }

    payload = json.dumps(
        {"hetero": compact_hetero, "causal": compact_causal, "complexity": compact_complexity},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    html = HTML_TEMPLATE.replace("__EMBEDDED_DATA__", payload)
    out_html = OUTPUT_GRAPH96_DIR / "graph_96_explorer.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"[OK] Interactive 96-variable visualization written to {out_html} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
