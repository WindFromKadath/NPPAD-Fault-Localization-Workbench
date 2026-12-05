"""Generate a self-contained interactive HTML visual comparison between
Data-Driven Discovered Causal Edges (`train_533`-only) and True Physical Edges
(`var70_phys_graph_v1.json`) for Stage 3.2.

Features (matching Stage 1's `graph_96_explorer.html` dark engineering aesthetic):
  - Tab 1: 70-Variable Clustered Network Overlay (18 PWR regions arranged in physical flow)
           with live TP (green) / Reversed (amber) / FP (red) / FN (blue) edge diff toggles,
           ground-truth scope switch (`All 119 Physical Edges` vs `Key 27 Release DAG`),
           algorithm switcher (`DD-Lag1`, `DD-Granger`, `DD-OnsetPrec`, `Hybrid-Corr0`, `Hybrid-CoocF1`),
           and click-to-spotlight Variable Forensic Inspector.
  - Tab 2: 70x70 Adjacency Matrix Diff Heatmap grouped by 18 regions with hover inspection.
  - Tab 3: S3.2 Controlled Perturbation Curves (Deletion / Reversal / Spurious Cliff) +
           Terminal Monitor Parent Forensic Comparison Table (`RM1..RM4, STRB, PRB, TRB`).

Reads:
  - data/processed/stage3/var70_phys_graph_v1.json
  - outputs/stage3/s3_2_results.json
  - train_533 trajectories (via `learn_train_dd_statistics` from `run_s3_2_data_driven_graph.py`)

Writes:
  - outputs/stage3/s3_2_graph_comparison_viz.html

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "src" / "stage2"))
sys.path.insert(0, str(ROOT_DIR / "src" / "stage3"))

from common import load_frozen_stage2_assets  # noqa: E402
from config import MAIN_WINDOW_POINTS  # noqa: E402
from run_s3_2_data_driven_graph import learn_train_dd_statistics  # noqa: E402
from s3_config import (  # noqa: E402
    MFM_COMPENSATORY_ACTUATORS,
    STAGE3_OUTPUTS_DIR,
    STAGE3_PROCESSED_DIR,
)

# Physical plant spatial grid for the 18 PWR regions (left=Primary -> mid=Secondary -> right=Aux/Cont/Rad)
REGION_BOX_LAYOUT: dict[str, tuple[float, float, float, float, str]] = {
    # (cx, cy, rx, ry, color)
    "CORE":      (165, 290, 115, 115, "#f97316"),
    "PRZR":      (165, 105,  88,  48, "#fb923c"),
    "RCS_BULK":  (165, 485,  88,  48, "#ea580c"),
    "HL_A":      (345, 175,  55,  36, "#ef4444"),
    "CL_A":      (345, 275,  62,  42, "#3b82f6"),
    "HL_B":      (345, 390,  55,  36, "#dc2626"),
    "CL_B":      (345, 490,  62,  42, "#2563eb"),
    "SG_A":      (520, 175,  72,  48, "#10b981"),
    "FW_A":      (520,  70,  52,  30, "#06b6d4"),
    "SG_B":      (520, 415,  72,  48, "#059669"),
    "FW_B":      (520, 525,  52,  30, "#0891b2"),
    "ST_A":      (690, 175,  58,  36, "#14b8a6"),
    "ST_B":      (690, 415,  58,  36, "#0d9488"),
    "TURB_COND": (830, 295,  58,  36, "#8b5cf6"),
    "CVCS":      (360, 615,  78,  36, "#a855f7"),
    "ECCS_RHR":  (550, 615,  78,  36, "#ec4899"),
    "CONT":      (755, 600,  92,  48, "#eab308"),
    "RAD_ENV":   (995, 325,  95, 165, "#f43f5e"),
}

REGION_ORDER_MATRIX: list[str] = [
    "CORE", "PRZR", "RCS_BULK", "HL_A", "CL_A", "HL_B", "CL_B",
    "SG_A", "FW_A", "ST_A", "SG_B", "FW_B", "ST_B", "TURB_COND",
    "CVCS", "ECCS_RHR", "CONT", "RAD_ENV",
]

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>S3.2 因果边可视化对照</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #151f32;
    --panel-2: #101828;
    --border: #26354d;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --tp: #34d399;
    --rev: #fbbf24;
    --fp: #f87171;
    --fn: #60a5fa;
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
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 12px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 700; }
  header p { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .tab-btn {
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600;
  }
  .tab-btn:hover { border-color: var(--accent); }
  .tab-btn.active { background: var(--accent); color: #082f49; border-color: var(--accent); }

  .controls-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px;
    padding: 10px 20px; background: var(--panel-2); border-bottom: 1px solid var(--border);
  }
  .ctrl-group { display: flex; align-items: center; gap: 6px; }
  .ctrl-label { font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; }
  select, input[type="text"] {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 9px; font-size: 12px; outline: none;
  }
  select:focus, input:focus { border-color: var(--accent); }
  .pill {
    display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px;
    border-radius: 999px; border: 1px solid var(--border); background: var(--panel);
    cursor: pointer; font-size: 12px; user-select: none; opacity: 0.45; transition: all 0.15s;
  }
  .pill.on { opacity: 1; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

  .kpi-bar {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 8px; padding: 10px 20px; background: var(--bg); border-bottom: 1px solid var(--border);
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 11px;
  }
  .kpi .kl { font-size: 11px; color: var(--muted); }
  .kpi .kv { font-size: 17px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi .ks { font-size: 11px; color: var(--muted); }

  .view { display: none; }
  .view.active { display: block; }

  .main-grid {
    display: grid; grid-template-columns: minmax(0, 1fr) 370px;
    min-height: calc(100vh - 210px);
  }
  @media (max-width: 1120px) { .main-grid { grid-template-columns: 1fr; } }
  .canvas-wrap {
    position: relative; background: #090f1d; overflow: hidden; border-right: 1px solid var(--border);
  }
  svg#netSvg { width: 100%; height: 690px; display: block; }
  .side-panel {
    background: var(--panel); padding: 14px 16px; overflow-y: auto; max-height: 690px;
  }
  .side-panel h3 { margin: 0 0 8px; font-size: 14px; color: var(--accent); }
  .side-panel h4 { margin: 12px 0 6px; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .badge {
    display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 700;
  }
  .b-tp { background: rgba(52,211,153,0.16); color: var(--tp); }
  .b-rev { background: rgba(251,191,36,0.18); color: var(--rev); }
  .b-fp { background: rgba(248,113,113,0.18); color: var(--fp); }
  .b-fn { background: rgba(96,165,250,0.18); color: var(--fn); }
  .edge-list { list-style: none; padding: 0; margin: 0; }
  .edge-list li {
    padding: 5px 8px; border-bottom: 1px solid rgba(51,65,85,0.55); font-size: 12px;
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
  }
  .edge-list li:hover { background: rgba(56,189,248,0.08); cursor: pointer; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }

  .matrix-wrap {
    display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: 16px; padding: 16px 20px;
  }
  @media (max-width: 1100px) { .matrix-wrap { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }
  .curves-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; padding: 16px 20px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; background: var(--panel-2); position: sticky; top: 0; }
  tr:hover td { background: rgba(56,189,248,0.06); }
  .hint { font-size: 11px; color: var(--muted); margin-top: 6px; }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 999; display: none;
    background: #0f172a; border: 1px solid var(--accent); border-radius: 6px;
    padding: 7px 10px; font-size: 12px; max-width: 320px; box-shadow: 0 8px 24px rgba(0,0,0,0.5);
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>NPPAD Stage 3.2 — 数据驱动推导边 vs 真实物理因果边可视化对照（70 维零泄漏）</h1>
    <p>全部数据驱动图严格仅在 <code>train_533</code> 上学习，与 <code>var70_phys_graph_v1.json</code>（119 物理边 / 27 释放 DAG）逐边比对</p>
  </div>
  <div class="tabs">
    <button class="tab-btn active" data-tab="netView">1. 70 维网络叠加对照</button>
    <button class="tab-btn" data-tab="matView">2. 70×70 邻接矩阵差异图</button>
    <button class="tab-btn" data-tab="curveView">3. 扰动退化曲线 &amp; 监测器法医表</button>
  </div>
</header>

<div class="controls-bar">
  <div class="ctrl-group">
    <span class="ctrl-label">数据驱动算法</span>
    <select id="ddSelect"></select>
  </div>
  <div class="ctrl-group">
    <span class="ctrl-label">真实边对照基准</span>
    <select id="refSelect">
      <option value="phys119">全部物理机制边（119 边）</option>
      <option value="zl27">关键零泄漏释放 DAG（27 边）</option>
    </select>
  </div>
  <div class="ctrl-group">
    <span class="ctrl-label">边层过滤</span>
    <span class="pill on" data-cat="TP"><span class="dot" style="background:var(--tp)"></span>命中真边 TP</span>
    <span class="pill on" data-cat="REV"><span class="dot" style="background:var(--rev)"></span>方向学反 REV</span>
    <span class="pill on" data-cat="FP"><span class="dot" style="background:var(--fp)"></span>假阳性伪边 FP</span>
    <span class="pill on" data-cat="FN"><span class="dot" style="background:var(--fn)"></span>漏检真边 FN</span>
  </div>
  <div class="ctrl-group">
    <span class="ctrl-label">变量聚焦</span>
    <input id="varSearch" type="text" placeholder="如 RM1, RM3, WLD, VOL..." list="varDatalist" style="width:165px" />
    <datalist id="varDatalist"></datalist>
    <button class="tab-btn" id="clearFocusBtn" style="padding:4px 8px;">重置</button>
  </div>
</div>

<div class="kpi-bar" id="kpiBar"></div>

<!-- TAB 1: Network Overlay -->
<div class="view active" id="netView">
  <div class="main-grid">
    <div class="canvas-wrap">
      <svg id="netSvg" viewBox="0 0 1120 690"></svg>
    </div>
    <div class="side-panel" id="inspectorPanel"></div>
  </div>
</div>

<!-- TAB 2: 70x70 Matrix Diff -->
<div class="view" id="matView">
  <div class="matrix-wrap">
    <div class="card" style="overflow:auto;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong>70 × 70 有向邻接矩阵差异对照（行 = 源变量 u，列 = 目标变量 v）</strong>
        <span class="hint">按 18 个压水堆物理区域分块；悬停格子查看精确边信息，点击聚焦该变量</span>
      </div>
      <svg id="matSvg" width="760" height="760" viewBox="0 0 760 760"></svg>
    </div>
    <div class="card" id="matSidePanel" style="max-height:800px;overflow-y:auto;"></div>
  </div>
</div>

<!-- TAB 3: Perturbation Curves & Forensic Table -->
<div class="view" id="curveView">
  <div class="curves-grid">
    <div class="card">
      <h3 style="margin:0 0 8px;color:var(--accent);">受控物理图扰动退化曲线（30 seeds × test_178, V-E5 引擎）</h3>
      <svg id="curveSvg" viewBox="0 0 560 320" style="width:100%;height:auto;"></svg>
      <p class="hint">
        横轴统一归一化为扰动程度（删边/反转：0%→100%；注伪边：0→+200 条）。<br/>
        <b>核心结论</b>：缺边（蓝线）平缓退化；仅反转 10%（橙线）暴跌 -19.5 pp；仅注入 <b>+10 条伪边</b>（红线）即断崖暴跌 <b>-36.6 pp</b>（0.978 → 0.612），直接解释纯数据驱动图为何崩塌。
      </p>
    </div>
    <div class="card">
      <h3 style="margin:0 0 8px;color:var(--accent);">各图来源 test_178 定位性能与翻转审计（vs 无图 V-E2）</h3>
      <div id="sourceTableWrap" style="max-height:330px;overflow:auto;"></div>
    </div>
  </div>
  <div style="padding:0 20px 24px;">
    <div class="card">
      <h3 style="margin:0 0 8px;color:var(--accent);">关键末端监测变量（RAD_ENV / CONT）父节点法医对照表</h3>
      <p class="hint" style="margin-bottom:8px;">直观展示“真实物理父节点”与各数据驱动方法在 <code>train_533</code> 上学出的前 3 个父节点（<span class="badge b-tp">TP</span> 命中、<span class="badge b-rev">REV</span> 反向、<span class="badge b-fp">FP</span> 伪边）。</p>
      <div id="forensicTableWrap" style="overflow-x:auto;"></div>
    </div>
  </div>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __PAYLOAD_JSON__;

const state = {
  ddKey: "dd_lag1",
  refKey: "phys119",
  cats: { TP: true, REV: true, FP: true, FN: true },
  focusVar: null,
  activeTab: "netView",
};

const nodeMap = {};
DATA.nodes.forEach(n => { nodeMap[n.id] = n; });

function getRefEdgeMap() {
  const list = state.refKey === "phys119" ? DATA.ref_edges.phys119 : DATA.ref_edges.zl27;
  const map = new Map();
  list.forEach(e => map.set(e.u + "->" + e.v, e));
  return map;
}

function classifyDiff() {
  const refMap = getRefEdgeMap();
  const ddObj = DATA.dd_methods[state.ddKey];
  const ddMap = new Map();
  ddObj.edges.forEach(e => ddMap.set(e.u + "->" + e.v, e));

  const edges = [];
  let tp = 0, rev = 0, fp = 0, fn = 0;

  ddObj.edges.forEach(e => {
    const k = e.u + "->" + e.v;
    const rk = e.v + "->" + e.u;
    if (refMap.has(k)) {
      tp++;
      edges.push({ u: e.u, v: e.v, cat: "TP", score: e.score, metric: ddObj.score_label, desc: refMap.get(k).desc, layer: refMap.get(k).layer });
    } else if (refMap.has(rk)) {
      rev++;
      edges.push({ u: e.u, v: e.v, cat: "REV", score: e.score, metric: ddObj.score_label, desc: "学反方向！真实边为 " + e.v + " → " + e.u + " (" + refMap.get(rk).desc + ")", layer: refMap.get(rk).layer });
    } else {
      fp++;
      edges.push({ u: e.u, v: e.v, cat: "FP", score: e.score, metric: ddObj.score_label, desc: "数据驱动假阳性伪边（物理图中无此直接有向边）", layer: "spurious" });
    }
  });

  refMap.forEach((re, k) => {
    const rk = re.v + "->" + re.u;
    if (!ddMap.has(k) && !ddMap.has(rk)) {
      fn++;
      edges.push({ u: re.u, v: re.v, cat: "FN", score: null, metric: "", desc: re.desc, layer: re.layer });
    }
  });

  return { edges, counts: { tp, rev, fp, fn, ddN: ddObj.edges.length, refN: refMap.size } };
}

function renderKPIs(diff) {
  const dd = DATA.dd_methods[state.ddKey];
  const c = diff.counts;
  const prec = c.ddN ? (c.tp / c.ddN) : 0;
  const rec = c.refN ? (c.tp / c.refN) : 0;
  const f1 = (prec + rec) ? (2 * prec * rec / (prec + rec)) : 0;
  const items = [
    { l: "数据驱动推导边数", v: c.ddN, s: "对照基准 " + c.refN + " 条真边", col: "var(--text)" },
    { l: "命中真边 TP", v: c.tp, s: "定向召回 " + (rec*100).toFixed(1) + "%", col: "var(--tp)" },
    { l: "方向学反 REV", v: c.rev, s: "采样混叠导致因果倒置", col: "var(--rev)" },
    { l: "假阳性伪边 FP", v: c.fp, s: "占比 " + (c.ddN ? (c.fp/c.ddN*100).toFixed(1) : "0.0") + "%", col: "var(--fp)" },
    { l: "漏检真边 FN", v: c.fn, s: "未从数据恢复的物理边", col: "var(--fn)" },
    { l: "定向边 F1", v: f1.toFixed(3), s: "Prec " + prec.toFixed(3) + " / Rec " + rec.toFixed(3), col: "var(--accent)" },
    { l: "test_178 Hit@1", v: dd.hit1.toFixed(4), s: "MRR " + dd.mrr.toFixed(4) + " | 翻转 +" + dd.w2r + "/-" + dd.r2w, col: dd.hit1 >= 0.5 ? "var(--tp)" : "var(--fp)" },
  ];
  document.getElementById("kpiBar").innerHTML = items.map(it =>
    `<div class="kpi"><div class="kl">${it.l}</div><div class="kv" style="color:${it.col}">${it.v}</div><div class="ks">${it.s}</div></div>`
  ).join("");
}

function showTip(ev, html) {
  const t = document.getElementById("tooltip");
  t.innerHTML = html;
  t.style.display = "block";
  t.style.left = Math.min(window.innerWidth - 340, ev.clientX + 14) + "px";
  t.style.top = Math.min(window.innerHeight - 130, ev.clientY + 14) + "px";
}
function hideTip() { document.getElementById("tooltip").style.display = "none"; }

function renderNetwork(diff) {
  const svg = document.getElementById("netSvg");
  const focus = state.focusVar;
  const catColors = { TP: "#34d399", REV: "#fbbf24", FP: "#f87171", FN: "#60a5fa" };
  let defs = `<defs>`;
  Object.entries(catColors).forEach(([cat, col]) => {
    defs += `<marker id="arr-${cat}" viewBox="0 0 10 10" refX="14" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="${col}" /></marker>`;
  });
  defs += `</defs>`;

  // Region boxes
  let regSvg = "";
  DATA.regions.forEach(r => {
    regSvg += `<g>
      <rect x="${r.cx - r.rx}" y="${r.cy - r.ry}" width="${r.rx*2}" height="${r.ry*2}" rx="12"
            fill="${r.color}" fill-opacity="0.06" stroke="${r.color}" stroke-opacity="0.35" stroke-width="1.2" />
      <text x="${r.cx - r.rx + 7}" y="${r.cy - r.ry + 13}" fill="${r.color}" font-size="10.5" font-weight="700">${r.id} (${r.count})</text>
    </g>`;
  });

  // Edges (draw FN -> FP -> REV -> TP so TP/REV sit on top)
  const zOrder = { FN: 1, FP: 2, REV: 3, TP: 4 };
  const visEdges = diff.edges
    .filter(e => state.cats[e.cat])
    .filter(e => !focus || e.u === focus || e.v === focus)
    .sort((a, b) => zOrder[a.cat] - zOrder[b.cat]);

  let edgeSvg = "";
  visEdges.forEach((e, idx) => {
    const a = nodeMap[e.u], b = nodeMap[e.v];
    const dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.hypot(dx, dy) || 1;
    const curve = Math.min(28, dist * 0.12) * (e.cat === "REV" ? -1.2 : 1.0);
    const mx = (a.x + b.x) / 2 - (dy / dist) * curve;
    const my = (a.y + b.y) / 2 + (dx / dist) * curve;
    const col = catColors[e.cat];
    const dash = e.cat === "FP" ? 'stroke-dasharray="4,3"' : (e.cat === "FN" ? 'stroke-dasharray="2,3"' : "");
    const op = focus ? 0.92 : (e.cat === "TP" || e.cat === "REV" ? 0.85 : (e.cat === "FP" ? 0.34 : 0.25));
    const sw = focus ? 2.2 : (e.cat === "TP" || e.cat === "REV" ? 2.0 : 1.1);
    edgeSvg += `<path class="edge-p" data-idx="${idx}" d="M ${a.x} ${a.y} Q ${mx} ${my} ${b.x} ${b.y}"
      fill="none" stroke="${col}" stroke-width="${sw}" stroke-opacity="${op}" ${dash} marker-end="url(#arr-${e.cat})" />`;
  });

  // Active neighbor set when focusing
  const activeNodes = new Set();
  if (focus) {
    activeNodes.add(focus);
    visEdges.forEach(e => { activeNodes.add(e.u); activeNodes.add(e.v); });
  }

  // Nodes
  let nodeSvg = "";
  DATA.nodes.forEach(n => {
    const isFocus = focus === n.id;
    const dim = focus && !activeNodes.has(n.id);
    const r = isFocus ? 9 : (n.is_root_truth ? 6.5 : 5);
    const fill = isFocus ? "#38bdf8" : (n.is_root_truth ? "#f8fafc" : "#cbd5e1");
    const stroke = isFocus ? "#fff" : (n.mfm_role === "compensatory_actuator" ? "#fbbf24" : "#0f172a");
    nodeSvg += `<g class="node-g" data-id="${n.id}" style="cursor:pointer;opacity:${dim ? 0.22 : 1}">
      <circle cx="${n.x}" cy="${n.y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${isFocus ? 2.2 : 1.4}" />
      <text x="${n.x}" y="${n.y - (r + 3)}" text-anchor="middle" fill="${isFocus ? '#38bdf8' : '#e2e8f0'}"
            font-size="${isFocus ? 11 : 9}" font-weight="${isFocus || n.is_root_truth ? 700 : 500}">${n.id}</text>
    </g>`;
  });

  svg.innerHTML = defs + regSvg + edgeSvg + nodeSvg;

  svg.querySelectorAll(".node-g").forEach(g => {
    const id = g.getAttribute("data-id");
    g.addEventListener("click", () => {
      state.focusVar = (state.focusVar === id) ? null : id;
      document.getElementById("varSearch").value = state.focusVar || "";
      renderAll();
    });
    g.addEventListener("mousemove", ev => {
      const n = nodeMap[id];
      showTip(ev, `<b>${n.id}</b> (${n.region})<br/>角色: <code>${n.mfm_role}</code><br/>${n.desc}<br/><span style="color:#94a3b8">点击聚焦其真实边与推导边</span>`);
    });
    g.addEventListener("mouseleave", hideTip);
  });

  svg.querySelectorAll(".edge-p").forEach(p => {
    const e = visEdges[parseInt(p.getAttribute("data-idx"), 10)];
    p.addEventListener("mousemove", ev => {
      const sc = e.score !== null ? `<br/>数据指标 (${e.metric}): <b>${e.score}</b>` : "";
      showTip(ev, `<span class="badge b-${e.cat.toLowerCase()}">${e.cat}</span> <b>${e.u} → ${e.v}</b>${sc}<br/>${e.desc}`);
    });
    p.addEventListener("mouseleave", hideTip);
  });
}

function renderInspector(diff) {
  const panel = document.getElementById("inspectorPanel");
  const dd = DATA.dd_methods[state.ddKey];
  if (!state.focusVar) {
    // Summary of top reversed + top TP + top FP edges
    const revs = diff.edges.filter(e => e.cat === "REV").slice(0, 10);
    const tps = diff.edges.filter(e => e.cat === "TP").slice(0, 10);
    const fps = diff.edges.filter(e => e.cat === "FP").sort((a,b) => (b.score||0)-(a.score||0)).slice(0, 10);
    const mkLi = e => `<li data-u="${e.u}" data-v="${e.v}"><span class="mono"><b>${e.u}</b> → <b>${e.v}</b></span><span class="badge b-${e.cat.toLowerCase()}">${e.score !== null ? e.score : e.cat}</span></li>`;
    panel.innerHTML = `
      <h3>全局边差异诊断：${dd.label}</h3>
      <p class="hint">点击左侧任意变量节点（推荐试点 <b>RM1, RM3, RM4, WLD, VOL, NSGA</b>）或下方列表行，立即聚焦该变量的“真实边 vs 推导边”。</p>
      <h4>1. 方向学反的典型因果边 REV (${diff.counts.rev})</h4>
      <ul class="edge-list">${revs.length ? revs.map(mkLi).join("") : "<li><span class='hint'>无反向边</span></li>"}</ul>
      <h4>2. 准确命中的物理真边 TP (${diff.counts.tp})</h4>
      <ul class="edge-list">${tps.length ? tps.map(mkLi).join("") : "<li><span class='hint'>无命中真边</span></li>"}</ul>
      <h4>3. 高分假阳性伪边 Top-10 FP (${diff.counts.fp})</h4>
      <ul class="edge-list">${fps.length ? fps.map(mkLi).join("") : "<li><span class='hint'>无伪边</span></li>"}</ul>
    `;
  } else {
    const v = state.focusVar;
    const n = nodeMap[v];
    const inE = diff.edges.filter(e => e.v === v);
    const outE = diff.edges.filter(e => e.u === v);
    const mkRow = (e, dir) => {
      const peer = dir === "in" ? e.u : e.v;
      const arrow = dir === "in" ? `${e.u} → ${v}` : `${v} → ${e.v}`;
      const sc = e.score !== null ? ` (${e.score})` : "";
      return `<li data-u="${peer}" data-v="${peer}"><span class="mono">${arrow}${sc}</span><span class="badge b-${e.cat.toLowerCase()}">${e.cat}</span></li>`;
    };
    panel.innerHTML = `
      <h3>变量法医聚焦：${n.id} <span style="font-size:12px;color:var(--muted)">(${n.region})</span></h3>
      <p style="margin:4px 0;">${n.desc}</p>
      <p class="hint">MFM 角色: <code>${n.mfm_role}</code> | 物理槽位: <code>${n.slot}</code></p>
      <h4>入边（指向 ${v} 的上游父节点：${inE.length} 条）</h4>
      <ul class="edge-list">${inE.length ? inE.map(e => mkRow(e, "in")).join("") : "<li><span class='hint'>无入边</span></li>"}</ul>
      <h4>出边（由 ${v} 指向的下游子节点：${outE.length} 条）</h4>
      <ul class="edge-list">${outE.length ? outE.map(e => mkRow(e, "out")).join("") : "<li><span class='hint'>无出边</span></li>"}</ul>
    `;
  }
  panel.querySelectorAll("li[data-u]").forEach(li => {
    li.addEventListener("click", () => {
      const target = li.getAttribute("data-v");
      state.focusVar = target;
      document.getElementById("varSearch").value = target;
      renderAll();
    });
  });
}

function renderMatrix(diff) {
  const svg = document.getElementById("matSvg");
  const order = DATA.matrix_order;
  const idxMap = {};
  order.forEach((v, i) => { idxMap[v] = i; });
  const padL = 56, padT = 56, cell = 9.8;
  const catColors = { TP: "#34d399", REV: "#fbbf24", FP: "#f87171", FN: "#3b82f6" };

  let out = `<rect x="${padL}" y="${padT}" width="${order.length*cell}" height="${order.length*cell}" fill="#090f1d" stroke="#334155" />`;

  // Region block boundaries
  let curR = null;
  order.forEach((v, i) => {
    const r = nodeMap[v].region;
    if (r !== curR) {
      const pos = padL + i * cell;
      out += `<line x1="${pos}" y1="${padT}" x2="${pos}" y2="${padT + order.length*cell}" stroke="#334155" stroke-width="0.7" />`;
      out += `<line x1="${padL}" y1="${padT + i*cell}" x2="${padL + order.length*cell}" y2="${padT + i*cell}" stroke="#334155" stroke-width="0.7" />`;
      out += `<text x="${padL - 4}" y="${padT + i*cell + 8}" text-anchor="end" fill="#94a3b8" font-size="8.5">${r}</text>`;
      out += `<text x="${pos + 4}" y="${padT - 5}" transform="rotate(-45 ${pos+4} ${padT-5})" fill="#94a3b8" font-size="8.5">${r}</text>`;
      curR = r;
    }
  });

  // Draw cells
  const vis = diff.edges.filter(e => state.cats[e.cat]);
  vis.forEach((e, idx) => {
    const r = idxMap[e.u], c = idxMap[e.v];
    if (r === undefined || c === undefined) return;
    const x = padL + c * cell + 0.6;
    const y = padT + r * cell + 0.6;
    const op = (state.focusVar && e.u !== state.focusVar && e.v !== state.focusVar) ? 0.18 : 0.95;
    out += `<rect class="mcell" data-idx="${idx}" x="${x}" y="${y}" width="${cell-1.2}" height="${cell-1.2}" rx="1.5"
      fill="${catColors[e.cat]}" fill-opacity="${op}" style="cursor:pointer" />`;
  });
  svg.innerHTML = out;

  svg.querySelectorAll(".mcell").forEach(rc => {
    const e = vis[parseInt(rc.getAttribute("data-idx"), 10)];
    rc.addEventListener("mousemove", ev => {
      const sc = e.score !== null ? ` | ${e.metric}=${e.score}` : "";
      showTip(ev, `<span class="badge b-${e.cat.toLowerCase()}">${e.cat}</span> <b>${e.u}</b> (${nodeMap[e.u].region}) → <b>${e.v}</b> (${nodeMap[e.v].region})${sc}<br/>${e.desc}`);
    });
    rc.addEventListener("mouseleave", hideTip);
    rc.addEventListener("click", () => {
      state.focusVar = e.v;
      document.getElementById("varSearch").value = e.v;
      switchTab("netView");
      renderAll();
    });
  });

  // Matrix side summary
  const c = diff.counts;
  document.getElementById("matSidePanel").innerHTML = `
    <h3 style="margin:0 0 8px;color:var(--accent);">矩阵稀疏度与假阳性结构解读</h3>
    <p>矩阵共 <b>70 × 69 = 4,830</b> 个有向候选边位：</p>
    <ul>
      <li>真实基准边仅占 <b>${c.refN}</b> 格（${(c.refN/4830*100).toFixed(2)}%）</li>
      <li><span class="badge b-tp">TP</span> 命中 <b>${c.tp}</b> 格</li>
      <li><span class="badge b-rev">REV</span> 对称镜像学反 <b>${c.rev}</b> 格</li>
      <li><span class="badge b-fp">FP</span> 散布全厂伪边 <b>${c.fp}</b> 格</li>
      <li><span class="badge b-fn">FN</span> 漏检物理边 <b>${c.fn}</b> 格</li>
    </ul>
    <p class="hint">切换到 <code>关键零泄漏释放 DAG (27 边)</code> 可以一眼看出：真实有效释放边高度集中在右侧 <b>RAD_ENV / CONT</b> 列，而纯数据驱动方法（Granger / Lag1 / Onset）在左上角一/二回路 28 节点强连通块内铺满了大量红色伪边。</p>
  `;
}

function renderCurvesAndTables() {
  // 1. Perturbation curves SVG
  const svg = document.getElementById("curveSvg");
  const W = 560, H = 310, pL = 48, pR = 20, pT = 20, pB = 42;
  const xS = f => pL + f * (W - pL - pR);
  const yS = v => pT + (1 - v) * (H - pT - pB);

  let s = "";
  [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(yv => {
    const y = yS(yv);
    s += `<line x1="${pL}" y1="${y}" x2="${W-pR}" y2="${y}" stroke="#26354d" stroke-width="1" />`;
    s += `<text x="${pL-6}" y="${y+4}" text-anchor="end" fill="#94a3b8" font-size="10">${yv.toFixed(1)}</text>`;
  });
  [0, 0.25, 0.5, 0.75, 1.0].forEach(xv => {
    const x = xS(xv);
    s += `<line x1="${x}" y1="${pT}" x2="${x}" y2="${H-pB}" stroke="#1e293b" stroke-width="1" />`;
    s += `<text x="${x}" y="${H-pB+15}" text-anchor="middle" fill="#94a3b8" font-size="10">${Math.round(xv*100)}%</text>`;
  });
  // No-graph baseline dashed line (0.4213)
  const yBase = yS(0.4213);
  s += `<line x1="${pL}" y1="${yBase}" x2="${W-pR}" y2="${yBase}" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.3" />`;
  s += `<text x="${W-pR-4}" y="${yBase-5}" text-anchor="end" fill="#94a3b8" font-size="10">无图基线 V-E2 (0.4213)</text>`;

  const drawSeries = (pts, col, name) => {
    const d = pts.map((pt, i) => (i ? "L" : "M") + xS(pt.x).toFixed(1) + "," + yS(pt.y).toFixed(1)).join(" ");
    let g = `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.4" />`;
    pts.forEach(pt => {
      g += `<circle class="cpt" cx="${xS(pt.x).toFixed(1)}" cy="${yS(pt.y).toFixed(1)}" r="4" fill="${col}" stroke="#0b1120" stroke-width="1.2"
        data-tip="${name} | ${pt.lbl}: Hit@1 = ${pt.y.toFixed(4)} ± ${pt.sd.toFixed(4)}" style="cursor:pointer" />`;
    });
    return g;
  };

  const p = DATA.perturb;
  s += drawSeries(p.edge_deletion_curve.map(r => ({ x: r.drop_frac, y: r.hit_at_1_mean, sd: r.hit_at_1_std, lbl: "删边 " + Math.round(r.drop_frac*100) + "%" })), "#60a5fa", "随机删边");
  s += drawSeries(p.edge_reversal_curve.map(r => ({ x: r.reverse_frac, y: r.hit_at_1_mean, sd: r.hit_at_1_std, lbl: "反转 " + Math.round(r.reverse_frac*100) + "%" })), "#fbbf24", "随机反转");
  s += drawSeries(p.spurious_injection_curve.map(r => ({ x: r.n_spurious_added / 200.0, y: r.hit_at_1_mean, sd: r.hit_at_1_std, lbl: "注伪边 +" + r.n_spurious_added })), "#f87171", "随机注伪边");

  // Legend
  s += `<g transform="translate(${pL+12}, ${H-14})" font-size="11">
    <circle cx="0" cy="-3" r="4" fill="#60a5fa"/><text x="8" y="0" fill="#e2e8f0">删边 (0→100%)</text>
    <circle cx="115" cy="-3" r="4" fill="#fbbf24"/><text x="123" y="0" fill="#e2e8f0">反转方向 (0→100%)</text>
    <circle cx="255" cy="-3" r="4" fill="#f87171"/><text x="263" y="0" fill="#e2e8f0">注入伪边 (+0→+200)</text>
  </g>`;
  svg.innerHTML = s;
  svg.querySelectorAll(".cpt").forEach(el => {
    el.addEventListener("mousemove", ev => showTip(ev, el.getAttribute("data-tip")));
    el.addEventListener("mouseleave", hideTip);
  });

  // 2. Source comparison table
  let tbl = `<table><thead><tr><th>图来源</th><th>边数</th><th>Dir-F1</th><th>Hit@1</th><th>MRR</th><th>翻转(+/-)</th></tr></thead><tbody>`;
  DATA.source_summary.forEach(r => {
    tbl += `<tr><td>${r.label}</td><td class="mono">${r.n_edges}</td><td class="mono">${r.dir_f1.toFixed(3)}</td>
      <td class="mono" style="font-weight:700;color:${r.hit1>=0.9?'var(--tp)':(r.hit1<0.3?'var(--fp)':'var(--text)')}">${r.hit1.toFixed(4)}</td>
      <td class="mono">${r.mrr.toFixed(4)}</td><td class="mono">+${r.w2r} / -${r.r2w}</td></tr>`;
  });
  tbl += `</tbody></table>`;
  document.getElementById("sourceTableWrap").innerHTML = tbl;

  // 3. Forensic terminal monitor table
  let ft = `<table><thead><tr><th>末端监测变量</th><th>真实物理父节点 (var70)</th><th>DD-Granger Top-3</th><th>DD-Lag1 Top-3</th><th>Hybrid-Corr0 Top-3</th><th>Hybrid-CoocF1 Top-3</th></tr></thead><tbody>`;
  DATA.forensic_monitors.forEach(row => {
    const fmt = arr => arr.map(x => `<span class="badge b-${x.cat.toLowerCase()}">${x.u} (${x.score})</span>`).join(" ");
    ft += `<tr><td class="mono"><b>${row.mon}</b> (${row.region})</td><td class="mono" style="color:var(--tp)">${row.true_parents.join(", ")}</td>
      <td>${fmt(row.dd_granger)}</td><td>${fmt(row.dd_lag1)}</td><td>${fmt(row.hybrid_corr0)}</td><td>${fmt(row.hybrid_cooc)}</td></tr>`;
  });
  ft += `</tbody></table>`;
  document.getElementById("forensicTableWrap").innerHTML = ft;
}

function switchTab(tabId) {
  state.activeTab = tabId;
  document.querySelectorAll(".tab-btn[data-tab]").forEach(b => b.classList.toggle("active", b.getAttribute("data-tab") === tabId));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === tabId));
}

function renderAll() {
  const diff = classifyDiff();
  renderKPIs(diff);
  renderNetwork(diff);
  renderInspector(diff);
  renderMatrix(diff);
}

// Init controls
const ddSel = document.getElementById("ddSelect");
Object.entries(DATA.dd_methods).forEach(([k, v]) => {
  const opt = document.createElement("option");
  opt.value = k;
  opt.textContent = v.label + " (E=" + v.edges.length + ", Hit@1=" + v.hit1.toFixed(3) + ")";
  ddSel.appendChild(opt);
});
ddSel.value = state.ddKey;
ddSel.addEventListener("change", e => { state.ddKey = e.target.value; renderAll(); });

document.getElementById("refSelect").addEventListener("change", e => { state.refKey = e.target.value; renderAll(); });
document.querySelectorAll(".pill").forEach(p => {
  p.addEventListener("click", () => {
    const c = p.getAttribute("data-cat");
    state.cats[c] = !state.cats[c];
    p.classList.toggle("on", state.cats[c]);
    renderAll();
  });
});

const dl = document.getElementById("varDatalist");
DATA.nodes.forEach(n => { const o = document.createElement("option"); o.value = n.id; dl.appendChild(o); });
const vs = document.getElementById("varSearch");
vs.addEventListener("change", () => {
  const val = vs.value.trim().toUpperCase();
  state.focusVar = nodeMap[val] ? val : null;
  renderAll();
});
document.getElementById("clearFocusBtn").addEventListener("click", () => {
  state.focusVar = null; vs.value = ""; renderAll();
});
document.querySelectorAll(".tab-btn[data-tab]").forEach(b => {
  b.addEventListener("click", () => switchTab(b.getAttribute("data-tab")));
});

renderCurvesAndTables();
renderAll();
</script>
</body>
</html>
"""


def layout_nodes_in_region(nodes_in_reg: list[dict[str, object]], box: tuple[float, float, float, float, str]) -> None:
    cx, cy, rx, ry, _ = box
    n = len(nodes_in_reg)
    if n == 1:
        nodes_in_reg[0]["x"] = round(cx, 1)
        nodes_in_reg[0]["y"] = round(cy + 6, 1)
        return
    # Clean grid inside the region box
    cols = max(1, min(n, int(math.ceil(math.sqrt(n * (rx / max(ry, 1.0)))))))
    rows = int(math.ceil(n / cols))
    x0, x1 = cx - rx + 26, cx + rx - 26
    y0, y1 = cy - ry + 32, cy + ry - 16
    for idx, node in enumerate(nodes_in_reg):
        r = idx // cols
        c = idx % cols
        # center last row
        in_row = cols if r < rows - 1 else (n - r * cols)
        fx = 0.5 if in_row == 1 else c / (in_row - 1)
        fy = 0.5 if rows == 1 else r / (rows - 1)
        node["x"] = round(x0 + fx * (x1 - x0), 1)
        node["y"] = round(y0 + fy * (y1 - y0), 1)


def main() -> None:
    STAGE3_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assets = load_frozen_stage2_assets()
    channels_meta: dict[str, dict[str, object]] = assets["channels_meta"]  # type: ignore[assignment]
    train_s = [s for s in assets["samples"] if s["split"] == "train"]  # type: ignore[index]

    g70 = json.loads((STAGE3_PROCESSED_DIR / "var70_phys_graph_v1.json").read_text(encoding="utf-8"))
    truth = json.loads((STAGE3_PROCESSED_DIR / "var70_root_truth_v1.json").read_text(encoding="utf-8"))["classes"]
    s32 = json.loads((STAGE3_OUTPUTS_DIR / "s3_2_results.json").read_text(encoding="utf-8"))

    root_truth_vars = {str(v) for cls, info in truth.items() if info["tier"] == "included_main" for v in info["root_var_set"]}

    vars70 = [str(n["id"]) for n in g70["nodes"]]
    v2reg = {str(n["id"]): str(n["region_v12_ccpg"]) for n in g70["nodes"]}
    n_v = len(vars70)

    # Compute exact train_533 DD statistics (identical to run_s3_2_data_driven_graph.py)
    dd_stats = learn_train_dd_statistics(train_s, vars70, channels_meta, MAIN_WINDOW_POINTS)
    r0: list[list[float]] = dd_stats["r0"]  # type: ignore[assignment]
    r_lag: list[list[float]] = dd_stats["r_lag"]  # type: ignore[assignment]
    f_gr: list[list[float]] = dd_stats["f_granger"]  # type: ignore[assignment]
    breach_cnt: Counter[str] = dd_stats["breach_cnt"]  # type: ignore[assignment]
    co_cnt: Counter[tuple[str, str]] = dd_stats["co_cnt"]  # type: ignore[assignment]
    strict_prec: Counter[tuple[str, str]] = dd_stats["strict_prec"]  # type: ignore[assignment]

    # Build reference physical edge lists
    phys119_edges = []
    for lname in ("intra_region_mechanism", "cross_region_transport", "stage3_zero_leak_bridge"):
        for e in g70["edge_layers"][lname]:
            phys119_edges.append({"u": str(e["source"]), "v": str(e["target"]), "layer": lname, "desc": str(e["description"])})
    zl27_edges = [
        e for e in phys119_edges
        if (v2reg[e["v"]] == "RAD_ENV") or (v2reg[e["u"]] == "RCS_BULK" and v2reg[e["v"]] == "CONT")
    ]

    # Build scored DD edge lists matching S3.2 exact definitions
    dd_granger = []
    for j in range(n_v):
        cands = [(f_gr[i][j], vars70[i]) for i in range(n_v) if i != j and f_gr[i][j] >= 25.0 and f_gr[i][j] > f_gr[j][i]]
        cands.sort(reverse=True)
        for sc, u in cands[:2]:
            dd_granger.append({"u": u, "v": vars70[j], "score": round(sc, 1)})

    dd_lag1 = []
    for j in range(n_v):
        cands = [(abs(r_lag[i][j]), vars70[i]) for i in range(n_v) if i != j and abs(r_lag[i][j]) >= 0.5 and abs(r_lag[i][j]) > abs(r_lag[j][i])]
        cands.sort(reverse=True)
        for sc, u in cands[:2]:
            dd_lag1.append({"u": u, "v": vars70[j], "score": round(sc, 3)})

    dd_onset = []
    for v in vars70:
        cands = []
        for u in vars70:
            if u == v:
                continue
            co = co_cnt[(u, v)]
            if co < 20:
                continue
            p_vu = co / max(breach_cnt[u], 1)
            sp_uv, sp_vu = strict_prec[(u, v)], strict_prec[(v, u)]
            if sp_uv > sp_vu and p_vu >= 0.7:
                cands.append(((sp_uv - sp_vu) / co * p_vu, u))
        cands.sort(reverse=True)
        for sc, u in cands[:2]:
            dd_onset.append({"u": u, "v": v, "score": round(sc, 3)})

    term_regs = {"RAD_ENV", "CONT"}
    hybrid_corr0 = []
    for j in range(n_v):
        v = vars70[j]
        if v2reg[v] not in term_regs:
            continue
        cands = [(abs(r0[i][j]), vars70[i]) for i in range(n_v) if i != j and v2reg[vars70[i]] not in term_regs and abs(r0[i][j]) >= 0.4]
        cands.sort(reverse=True)
        for sc, u in cands[:3]:
            hybrid_corr0.append({"u": u, "v": v, "score": round(sc, 3)})

    hybrid_cooc = []
    for v in vars70:
        if v2reg[v] not in term_regs:
            continue
        cands = []
        for u in vars70:
            if u == v or v2reg[u] in term_regs or u in MFM_COMPENSATORY_ACTUATORS:
                continue
            co = co_cnt[(u, v)]
            if co < 20:
                continue
            p_vu = co / max(breach_cnt[u], 1)
            p_uv = co / max(breach_cnt[v], 1)
            if p_vu >= 0.5:
                cands.append((2 * p_vu * p_uv / (p_vu + p_uv + 1e-12), u))
        cands.sort(reverse=True)
        for sc, u in cands[:3]:
            hybrid_cooc.append({"u": u, "v": v, "score": round(sc, 3)})

    # Map metrics from s3_2_results.json
    s32_by_key = {str(r["key"]): r for r in s32["graph_source_comparison"]}

    def pack_dd(key: str, label: str, score_label: str, edges: list[dict[str, object]]) -> dict[str, object]:
        row = s32_by_key[key]
        return {
            "label": label,
            "score_label": score_label,
            "edges": edges,
            "hit1": row["test_178_gp"]["hit_at_1"],
            "mrr": row["test_178_gp"]["mrr"],
            "w2r": row["flips_vs_ve2_test178"]["wrong_to_right"],
            "r2w": row["flips_vs_ve2_test178"]["right_to_wrong"],
        }

    dd_methods = {
        "dd_lag1": pack_dd("dd_lag1", "纯数据驱动：DD-Lag1-Full (滞后互相关)", "|r_lag1|", dd_lag1),
        "dd_granger": pack_dd("dd_granger", "纯数据驱动：DD-Granger-Full (Granger F检验)", "F-stat", dd_granger),
        "dd_onset": pack_dd("dd_onset", "纯数据驱动：DD-OnsetPrec-Full (首跳先后序)", "prec_score", dd_onset),
        "hybrid_corr0": pack_dd("hybrid_corr0", "弱先验混合：Hybrid-DD-Corr0-Release", "|r0|", hybrid_corr0),
        "hybrid_cooc": pack_dd("hybrid_cooc", "弱先验混合：Hybrid-DD-CoocF1-Release", "Cooc-F1", hybrid_cooc),
    }

    # Layout 70 nodes inside 18 region boxes
    nodes_out: list[dict[str, object]] = []
    by_reg: dict[str, list[dict[str, object]]] = {r: [] for r in REGION_BOX_LAYOUT}
    for n in g70["nodes"]:
        vid = str(n["id"])
        reg = str(n["region_v12_ccpg"])
        obj = {
            "id": vid,
            "region": reg,
            "slot": str(n["slot"]),
            "mfm_role": str(n["mfm_role"]),
            "desc": str(n["description"]),
            "is_root_truth": vid in root_truth_vars,
            "x": 0.0,
            "y": 0.0,
        }
        nodes_out.append(obj)
        by_reg[reg].append(obj)

    regions_out = []
    for reg, box in REGION_BOX_LAYOUT.items():
        layout_nodes_in_region(by_reg[reg], box)
        regions_out.append({"id": reg, "cx": box[0], "cy": box[1], "rx": box[2], "ry": box[3], "color": box[4], "count": len(by_reg[reg])})

    matrix_order = [str(n["id"]) for r in REGION_ORDER_MATRIX for n in by_reg[r]]
    assert len(matrix_order) == 70

    # Forensic table for key terminal monitors
    phys119_set = {(e["u"], e["v"]) for e in phys119_edges}
    forensic_monitors = []
    for mon in ["RM1", "RM2", "RM3", "RM4", "STRB", "PRB", "TRB"]:
        true_pa = sorted(e["u"] for e in phys119_edges if e["v"] == mon)
        row_obj: dict[str, object] = {"mon": mon, "region": v2reg[mon], "true_parents": true_pa}
        for k, elist in [
            ("dd_granger", dd_granger),
            ("dd_lag1", dd_lag1),
            ("hybrid_corr0", hybrid_corr0),
            ("hybrid_cooc", hybrid_cooc),
        ]:
            pa_items = []
            for e in [x for x in elist if x["v"] == mon][:3]:
                u = str(e["u"])
                cat = "TP" if (u, mon) in phys119_set else ("REV" if (mon, u) in phys119_set else "FP")
                pa_items.append({"u": u, "score": e["score"], "cat": cat})
            row_obj[k] = pa_items
        forensic_monitors.append(row_obj)

    source_summary = [
        {
            "label": r["label"],
            "n_edges": r["topology_vs_phys"]["n_edges"],
            "dir_f1": r["topology_vs_phys"]["directed_f1"],
            "hit1": r["test_178_gp"]["hit_at_1"],
            "mrr": r["test_178_gp"]["mrr"],
            "w2r": r["flips_vs_ve2_test178"]["wrong_to_right"],
            "r2w": r["flips_vs_ve2_test178"]["right_to_wrong"],
        }
        for r in s32["graph_source_comparison"]
    ]

    payload = {
        "nodes": nodes_out,
        "regions": regions_out,
        "matrix_order": matrix_order,
        "ref_edges": {"phys119": phys119_edges, "zl27": zl27_edges},
        "dd_methods": dd_methods,
        "perturb": s32["perturbation_curves_test178"],
        "source_summary": source_summary,
        "forensic_monitors": forensic_monitors,
    }

    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    out_html = STAGE3_OUTPUTS_DIR / "s3_2_graph_comparison_viz.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"[OK] Interactive S3.2 edge comparison visualizer written to: {out_html} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
