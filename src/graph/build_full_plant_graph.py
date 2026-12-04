"""Build the complete PCTRAN PWR 3-Loop physical network graph (18 nodes, 96 variables)
and compute empirical data complexity metrics across all 1,217 NPPAD trajectories.

Grounded 1-to-1 in Qi et al. (2022) Scientific Data 9:766 (Figs. 1, 2, 4) and
NPPAD pinned commit a8d54ed0ed2c037bd39938d51f46c8f0df94b002.
Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_NPPAD_DIR = ROOT_DIR / "data" / "raw" / "NPPAD"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs" / "complexity"

UPSTREAM_COMMIT = "a8d54ed0ed2c037bd39938d51f46c8f0df94b002"
GRAPH_VERSION = "pctran-3loop-full-plant-v1.1"

# ---------------------------------------------------------------------------
# 1. Complete 18-Node Full-Plant Physical Network (PCTRAN PWR 3-Loop Fig. 2)
# ---------------------------------------------------------------------------

NODES: list[dict[str, object]] = [
    # Primary Circuit (7 nodes)
    {
        "id": "CORE",
        "label": "堆芯 / 压力容器",
        "label_en": "Reactor Core (RPV)",
        "subsystem": "primary",
        "side": "shared",
        "lump_factor": "3-loop center",
        "x": 500,
        "y": 325,
        "desc": "中心核热源与燃料组件，向 A(1x)/B(2x) 两条热段输出冷却剂并接收冷段回流。",
    },
    {
        "id": "PRZR",
        "label": "稳压器",
        "label_en": "Pressurizer (PRZR)",
        "subsystem": "primary",
        "side": "shared",
        "lump_factor": "shared (V2)",
        "x": 500,
        "y": 145,
        "desc": "一回路压力与水位控制体（Fig.2 波动管画于 A 侧热段，Fig.4 方程耦合集总 RCS）。",
    },
    {
        "id": "HL_A",
        "label": "热段 A",
        "label_en": "Hot Leg A (1x)",
        "subsystem": "primary",
        "side": "A",
        "lump_factor": "1x loop",
        "x": 355,
        "y": 240,
        "desc": "单环路 A 一回路高温出口管道（温度 THA、过冷度 SCMA）。",
    },
    {
        "id": "HL_B",
        "label": "热段 B (2x)",
        "label_en": "Hot Leg B (2x lumped)",
        "subsystem": "primary",
        "side": "B",
        "lump_factor": "2x lumped",
        "x": 645,
        "y": 240,
        "desc": "双合并环路 B 一回路高温出口管道（温度 THB、过冷度 SCMB）。",
    },
    {
        "id": "CL_A",
        "label": "冷段 / 主泵 A",
        "label_en": "Cold Leg & RCP A (1x)",
        "subsystem": "primary",
        "side": "A",
        "lump_factor": "1x loop",
        "x": 355,
        "y": 410,
        "desc": "单环路 A 主泵与冷段回流管（TCA、额定流量 16516 t/h）。",
    },
    {
        "id": "CL_B",
        "label": "冷段 / 主泵 B (2x)",
        "label_en": "Cold Leg & RCP B (2x)",
        "subsystem": "primary",
        "side": "B",
        "lump_factor": "2x lumped",
        "x": 645,
        "y": 410,
        "desc": "双合并环路 B 主泵与冷段回流管（TCB、额定流量 33032 t/h = 2x A）。",
    },
    {
        "id": "RCS_BULK",
        "label": "一回路水装量 / 活度",
        "label_en": "RCS Bulk & Coolant Activity",
        "subsystem": "primary",
        "side": "shared",
        "lump_factor": "shared (V1)",
        "x": 500,
        "y": 460,
        "desc": "一回路总液相体积、空泡份额、破口泄放（VOL, VOID, WLR, HLW）及主冷却剂放射性活度（RC87, RC131）。",
    },
    # Secondary Circuit (7 nodes)
    {
        "id": "SG_A",
        "label": "蒸汽发生器 A (1x)",
        "label_en": "Steam Generator A (1x SG)",
        "subsystem": "secondary",
        "side": "A",
        "lump_factor": "1x SG",
        "x": 205,
        "y": 315,
        "desc": "单台 SG-A（971 MW），一二回路换热界面；WTRA 为直接传热管破裂泄漏量（禁用）。",
    },
    {
        "id": "SG_B",
        "label": "蒸汽发生器 B (2x)",
        "label_en": "Steam Generator B (2x SG)",
        "subsystem": "secondary",
        "side": "B",
        "lump_factor": "2x SG lumped",
        "x": 795,
        "y": 315,
        "desc": "两台集总 SG-B（1942 MW = 2x A）；WTRB 为直接传热管破裂泄漏量（禁用）。",
    },
    {
        "id": "ST_A",
        "label": "主蒸汽支路 A",
        "label_en": "Steam Line A (1x)",
        "subsystem": "secondary",
        "side": "A",
        "lump_factor": "1x loop",
        "x": 205,
        "y": 145,
        "desc": "SG-A 蒸汽出口（1916 t/h）及大气排放/安全阀（WRLA）。",
    },
    {
        "id": "ST_B",
        "label": "主蒸汽支路 B (2x)",
        "label_en": "Steam Line B (2x)",
        "subsystem": "secondary",
        "side": "B",
        "lump_factor": "2x lumped",
        "x": 795,
        "y": 145,
        "desc": "SG-B 蒸汽出口（3832 t/h = 2x A）及大气排放/安全阀（WRLB）。",
    },
    {
        "id": "FW_A",
        "label": "给水支路 A",
        "label_en": "Feedwater Line A (1x)",
        "subsystem": "secondary",
        "side": "A",
        "lump_factor": "1x loop",
        "x": 205,
        "y": 485,
        "desc": "SG-A 主给水支路（1916 t/h），受液位三冲量自动调节。",
    },
    {
        "id": "FW_B",
        "label": "给水支路 B (2x)",
        "label_en": "Feedwater Line B (2x)",
        "subsystem": "secondary",
        "side": "B",
        "lump_factor": "2x lumped",
        "x": 795,
        "y": 485,
        "desc": "SG-B 主给水支路（3832 t/h = 2x A），含给水破口总量 WFLB 监测。",
    },
    {
        "id": "TURB_COND",
        "label": "汽轮机 / 凝汽器 / 辐射",
        "label_en": "Turbine, Condenser & Sec. Rad",
        "subsystem": "secondary",
        "side": "shared",
        "lump_factor": "plant-wide",
        "x": 500,
        "y": 55,
        "desc": "二回路公共蒸汽母管与汽轮机负荷（TBLD）、SG 总泄漏（SGLK）以及蒸汽线/凝汽器抽气辐射监测（RM2, RM3）。",
    },
    # Safety, Auxiliary, Containment & Off-Site Radiation Systems (4 nodes)
    {
        "id": "CVCS",
        "label": "化容系统 (CVCS)",
        "label_en": "Chemical & Volume Control",
        "subsystem": "safety",
        "side": "shared",
        "lump_factor": "auxiliary",
        "x": 175,
        "y": 585,
        "desc": "上充/下泄流量与一回路硼浓度控制（WCHG, WLD, PPM）；下泄管位于辅助厂房（LLB 入口）。",
    },
    {
        "id": "ECCS_RHR",
        "label": "安注 / 余排 (ECCS)",
        "label_en": "ECCS & RHR Systems",
        "subsystem": "safety",
        "side": "shared",
        "lump_factor": "safety",
        "x": 395,
        "y": 585,
        "desc": "高/低压安注、安注箱、换料水箱及余热排出（WHPI, WECS, WLPI, WCFT, TKLV, QRHR）。",
    },
    {
        "id": "CONT",
        "label": "安全壳热工 / 腔室",
        "label_en": "Containment & Cavity",
        "subsystem": "containment",
        "side": "shared",
        "lump_factor": "containment",
        "x": 615,
        "y": 585,
        "desc": "安全壳压力/温度/水池液位/氢气/喷淋/风机冷却/壳内辐射（PRB, TRB, WBK, WCSP, MH2, RM1）与熔融物/MCCI（TDBR, MDBR 等）。",
    },
    {
        "id": "RAD_ENV",
        "label": "外排释放 / 辐射剂量",
        "label_en": "Radiological Release & EAB Dose",
        "subsystem": "radiation",
        "side": "shared",
        "lump_factor": "plant-wide / EAB",
        "x": 835,
        "y": 585,
        "desc": "辅助厂房空气监测（RM4）、安全壳/SG安全阀/凝汽器放射性外排率（STRB, STSG, STTB）与场外 EAB 剂量率（DTHY, DWB）。",
    },
]

# Directed physical edges grounded in PCTRAN Fig. 2 & Fig. 4
EDGES: list[dict[str, str]] = [
    # Primary loop A & B circulation
    {"source": "CORE", "target": "HL_A", "type": "primary_coolant", "label": "热段A流出"},
    {"source": "HL_A", "target": "SG_A", "type": "heat_transfer", "label": "一次侧入SG-A"},
    {"source": "SG_A", "target": "CL_A", "type": "primary_coolant", "label": "SG-A出冷段A"},
    {"source": "CL_A", "target": "CORE", "type": "primary_coolant", "label": "主泵A回堆芯"},
    {"source": "CORE", "target": "HL_B", "type": "primary_coolant", "label": "热段B(2x)流出"},
    {"source": "HL_B", "target": "SG_B", "type": "heat_transfer", "label": "一次侧入SG-B"},
    {"source": "SG_B", "target": "CL_B", "type": "primary_coolant", "label": "SG-B出冷段B"},
    {"source": "CL_B", "target": "CORE", "type": "primary_coolant", "label": "主泵B回堆芯"},
    # Primary pressure & bulk inventory coupling
    {"source": "CORE", "target": "PRZR", "type": "pressure_coupling", "label": "集总压力耦合(Fig.4)"},
    {"source": "HL_A", "target": "PRZR", "type": "pressure_coupling", "label": "波动管(Fig.2外观)"},
    {"source": "CORE", "target": "RCS_BULK", "type": "primary_coolant", "label": "RCS水装量/空泡/活度"},
    {"source": "RCS_BULK", "target": "PRZR", "type": "pressure_coupling", "label": "水容积↔稳压器水位"},
    # Secondary steam & feedwater loop
    {"source": "SG_A", "target": "ST_A", "type": "secondary_steam", "label": "主蒸汽A"},
    {"source": "SG_B", "target": "ST_B", "type": "secondary_steam", "label": "主蒸汽B(2x)"},
    {"source": "ST_A", "target": "TURB_COND", "type": "secondary_steam", "label": "汇入主蒸汽母管"},
    {"source": "ST_B", "target": "TURB_COND", "type": "secondary_steam", "label": "汇入主蒸汽母管"},
    {"source": "TURB_COND", "target": "FW_A", "type": "secondary_fw", "label": "给水母管→A"},
    {"source": "TURB_COND", "target": "FW_B", "type": "secondary_fw", "label": "给水母管→B(2x)"},
    {"source": "FW_A", "target": "SG_A", "type": "secondary_fw", "label": "给水入SG-A"},
    {"source": "FW_B", "target": "SG_B", "type": "secondary_fw", "label": "给水入SG-B"},
    # CVCS, ECCS & RHR pathways
    {"source": "CVCS", "target": "RCS_BULK", "type": "safety_aux", "label": "上充/下泄水装量调节"},
    {"source": "CVCS", "target": "CORE", "type": "safety_aux", "label": "硼浓度调节(PPM→RHBR)"},
    {"source": "ECCS_RHR", "target": "RCS_BULK", "type": "safety_aux", "label": "高/低压安注与蓄压补水"},
    {"source": "ECCS_RHR", "target": "CORE", "type": "safety_aux", "label": "堆芯再淹没与余热排出"},
    # Containment thermal-hydraulics & severe accident pathways
    {"source": "RCS_BULK", "target": "CONT", "type": "release_rad", "label": "一回路破口进安全壳"},
    {"source": "PRZR", "target": "CONT", "type": "release_rad", "label": "PORV/安全阀泄放进安全壳"},
    {"source": "CORE", "target": "CONT", "type": "release_rad", "label": "包壳氧化产氢/熔融物入腔室"},
    {"source": "ST_A", "target": "CONT", "type": "release_rad", "label": "安全壳内蒸汽破口(SLBIC)"},
    {"source": "FW_B", "target": "CONT", "type": "release_rad", "label": "给水破口泄放进安全壳(FLB)"},
    # Radiological environmental release & EAB dose pathways
    {"source": "CVCS", "target": "RAD_ENV", "type": "release_rad", "label": "辅房下泄破口监测RM4"},
    {"source": "CONT", "target": "RAD_ENV", "type": "release_rad", "label": "安全壳泄漏外排STRB→剂量"},
    {"source": "ST_A", "target": "RAD_ENV", "type": "release_rad", "label": "SG-A安全阀外排STSG"},
    {"source": "ST_B", "target": "RAD_ENV", "type": "release_rad", "label": "SG-B安全阀外排STSG"},
    {"source": "TURB_COND", "target": "RAD_ENV", "type": "release_rad", "label": "凝汽器抽气外排STTB→场外剂量"},
]

# Complete 100% mapping of ALL 96 non-TIME variables -> 18 nodes
VAR_TO_NODE: dict[str, str] = {
    # CORE (19)
    "TAVG": "CORE", "QMWT": "CORE", "LVCR": "CORE", "FRCL": "CORE", "DNBR": "CORE",
    "RHBR": "CORE", "RHMT": "CORE", "RHFL": "CORE", "RHRD": "CORE", "RH": "CORE",
    "PWNT": "CORE", "PWR": "CORE", "TFSB": "CORE", "TFPK": "CORE", "TF": "CORE",
    "TPCT": "CORE", "FRZR": "CORE", "TSLP": "CORE", "RRCO": "CORE",
    # PRZR (7)
    "P": "PRZR", "LVPZ": "PRZR", "WUP": "PRZR", "HUP": "PRZR", "TSAT": "PRZR",
    "WSPY": "PRZR", "HTR": "PRZR",
    # HL_A / HL_B (4)
    "THA": "HL_A", "SCMA": "HL_A",
    "THB": "HL_B", "SCMB": "HL_B",
    # CL_A / CL_B (6)
    "TCA": "CL_A", "WRCA": "CL_A", "RRCA": "CL_A",
    "TCB": "CL_B", "WRCB": "CL_B", "RRCB": "CL_B",
    # RCS_BULK (6) - inventory + primary coolant radioactivity
    "VOL": "RCS_BULK", "VOID": "RCS_BULK", "WLR": "RCS_BULK", "HLW": "RCS_BULK",
    "RC87": "RCS_BULK", "RC131": "RCS_BULK",
    # SG_A / SG_B (10)
    "PSGA": "SG_A", "LSGA": "SG_A", "QMGA": "SG_A", "NSGA": "SG_A", "WTRA": "SG_A",
    "PSGB": "SG_B", "LSGB": "SG_B", "QMGB": "SG_B", "NSGB": "SG_B", "WTRB": "SG_B",
    # ST_A / ST_B (4)
    "WSTA": "ST_A", "WRLA": "ST_A",
    "WSTB": "ST_B", "WRLB": "ST_B",
    # FW_A / FW_B (3)
    "WFWA": "FW_A",
    "WFWB": "FW_B", "WFLB": "FW_B",
    # TURB_COND (4) - secondary header, turbine, condenser & secondary rad monitors
    "TBLD": "TURB_COND", "SGLK": "TURB_COND", "RM2": "TURB_COND", "RM3": "TURB_COND",
    # CVCS (3)
    "WCHG": "CVCS", "WLD": "CVCS", "PPM": "CVCS",
    # ECCS_RHR (6)
    "WHPI": "ECCS_RHR", "WECS": "ECCS_RHR", "QRHR": "ECCS_RHR",
    "WCFT": "ECCS_RHR", "WLPI": "ECCS_RHR", "TKLV": "ECCS_RHR",
    # CONT (18) - containment thermal-hydraulics, air monitor & severe accident cavity
    "PRB": "CONT", "PRBA": "CONT", "TRB": "CONT", "LWRB": "CONT",
    "QFCL": "CONT", "WBK": "CONT", "WCSP": "CONT", "MH2": "CONT",
    "CNH2": "CONT", "RM1": "CONT", "RBLK": "CONT", "MBK": "CONT",
    "EBK": "CONT", "TDBR": "CONT", "MDBR": "CONT", "MCRT": "CONT",
    "MGAS": "CONT", "TCRT": "CONT",
    # RAD_ENV (6) - auxiliary building monitor, environmental release rates & EAB doses
    "RM4": "RAD_ENV", "STRB": "RAD_ENV", "STSG": "RAD_ENV",
    "STTB": "RAD_ENV", "DTHY": "RAD_ENV", "DWB": "RAD_ENV",
}

DIRECT_LEAK_VARS = {"WTRA", "WTRB", "WLR", "WBK", "WFLB", "MBK", "EBK"}

ACCIDENT_META: dict[str, dict[str, object]] = {
    "Normal": {"zh": "满功率稳态", "entry_nodes": [], "category": "normal", "malf_id": None},
    "SGATR": {"zh": "SG-A 传热管破裂", "entry_nodes": ["SG_A"], "category": "primary_secondary", "malf_id": 10},
    "SGBTR": {"zh": "SG-B 传热管破裂", "entry_nodes": ["SG_B"], "category": "primary_secondary", "malf_id": 11},
    "LOCA": {"zh": "热段失水事故", "entry_nodes": ["HL_A", "RCS_BULK"], "category": "primary_break", "malf_id": 1},
    "LOCAC": {"zh": "冷段失水事故", "entry_nodes": ["CL_A", "RCS_BULK"], "category": "primary_break", "malf_id": 2},
    "SLBIC": {"zh": "安全壳内蒸汽管破裂", "entry_nodes": ["ST_A", "CONT"], "category": "secondary_break", "malf_id": 3},
    "SLBOC": {"zh": "安全壳外蒸汽管破裂", "entry_nodes": ["ST_A", "TURB_COND", "RAD_ENV"], "category": "secondary_break", "malf_id": 4},
    "FLB": {"zh": "主给水管破裂", "entry_nodes": ["FW_B", "SG_B", "CONT"], "category": "secondary_break", "malf_id": 13},
    "LLB": {"zh": "下泄管破裂", "entry_nodes": ["CVCS", "RCS_BULK", "RAD_ENV"], "category": "aux_break", "malf_id": 20},
    "MD": {"zh": "慢化剂稀释", "entry_nodes": ["CVCS", "CORE"], "category": "reactivity", "malf_id": 14},
    "RW": {"zh": "控制棒提出", "entry_nodes": ["CORE"], "category": "reactivity", "malf_id": 12},
    "RI": {"zh": "控制棒插入", "entry_nodes": ["CORE"], "category": "reactivity", "malf_id": 12},
    "LR": {"zh": "甩负荷", "entry_nodes": ["TURB_COND"], "category": "secondary_transient", "malf_id": 15},
    "TT": {"zh": "汽轮机跳闸", "entry_nodes": ["TURB_COND"], "category": "secondary_transient", "malf_id": 9},
    "LOF": {"zh": "主泵卡轴失流", "entry_nodes": ["CL_A", "CORE"], "category": "flow_loss", "malf_id": 7},
    "LACP": {"zh": "全厂断电", "entry_nodes": ["CL_A", "CL_B", "FW_A", "FW_B"], "category": "power_loss", "malf_id": 6},
    "ATWS": {"zh": "未停堆预期瞬态", "entry_nodes": ["CORE", "TURB_COND"], "category": "reactivity", "malf_id": 8},
    "SP": {"zh": "安全壳氢燃火花", "entry_nodes": ["CONT"], "category": "containment", "malf_id": 5},
}


def load_normal_trajectory(base_cols: list[str]) -> tuple[dict[float, list[float]], list[float], list[float]]:
    """Load exact undisturbed IC #1 steady-state baseline (ATWS/1.csv).

    Note: Upstream Normal/1.csv unexpectedly closes FWIV #4 at t=0.0s (per
    Normal/1Transient Report.txt), whereas ATWS/1.csv matches all accident runs
    bit-for-bit over t=0..100s and stays undisturbed for 5,790s.
    """
    norm_path = RAW_NPPAD_DIR / "Operation_csv_data" / "ATWS" / "1.csv"
    by_time: dict[float, list[float]] = {}
    last_vals: list[float] = []
    with norm_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        hdr = next(reader)
        idx_t = hdr.index("TIME")
        col_idx = [hdr.index(c) for c in base_cols]
        for row in reader:
            if not row:
                continue
            t = float(row[idx_t])
            vals = [float(row[ci]) for ci in col_idx]
            by_time[t] = vals
            last_vals = vals
    # Relative tolerance floor for exact pointwise comparison against Normal(t)
    t0 = by_time[0.0]
    scales = [max(abs(v), 1.0) for v in t0]
    return by_time, last_vals, scales


def parse_report_events(txt_path: Path) -> dict[str, object]:
    if not txt_path.exists():
        return {"has_scram": False, "scram_time_s": None, "has_hpi": False, "has_spray": False}
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    scram = re.search(r"([0-9]+\.[0-9]+)\s+sec,\s+Reactor Scram", text)
    hpi = bool(re.search(r"HPI Pump", text))
    spray = bool(re.search(r"Ctmt Spray Starts", text))
    return {
        "has_scram": scram is not None,
        "scram_time_s": float(scram.group(1)) if scram else None,
        "has_hpi": hpi,
        "has_spray": spray,
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Verify exact 96-variable coverage
    sample_hdr_path = RAW_NPPAD_DIR / "Operation_csv_data" / "SGATR" / "1.csv"
    with sample_hdr_path.open("r", encoding="utf-8", newline="") as f:
        header_97 = next(csv.reader(f))
    base_cols = [c for c in header_97 if c != "TIME"]
    assert set(base_cols) == set(VAR_TO_NODE.keys()), (
        f"Unmapped={set(base_cols)-set(VAR_TO_NODE.keys())}, Extra={set(VAR_TO_NODE.keys())-set(base_cols)}"
    )

    norm_by_time, norm_last, col_scales = load_normal_trajectory(base_cols)
    rel_tol = 1e-4  # 0.01% relative deviation from matched-time Normal(t)
    abs_tol = 1e-5
    node_ids = [str(n["id"]) for n in NODES]

    # Build node -> vars list
    node_to_vars: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for c in base_cols:
        node_to_vars[VAR_TO_NODE[c]].append(c)
    for n in NODES:
        nid = str(n["id"])
        n["variables"] = node_to_vars[nid]
        n["n_variables"] = len(node_to_vars[nid])
        n["direct_leak_variables"] = [v for v in node_to_vars[nid] if v in DIRECT_LEAK_VARS]

    # Scan ALL 1,217 trajectories across all 18 classes
    op_root = RAW_NPPAD_DIR / "Operation_csv_data"
    txt_root = RAW_NPPAD_DIR / "NPPAD"
    class_dirs = sorted([d for d in op_root.iterdir() if d.is_dir()], key=lambda p: p.name)

    class_summaries: dict[str, dict[str, object]] = {}
    node_class_early: dict[str, set[str]] = {nid: set() for nid in node_ids}
    node_class_full: dict[str, set[str]] = {nid: set() for nid in node_ids}

    total_trajs = 0
    for cdir in class_dirs:
        cls = cdir.name
        csv_files = sorted(cdir.glob("*.csv"), key=lambda p: float(p.stem))
        n_files = len(csv_files)
        total_trajs += n_files

        n_scram = 0
        n_hpi = 0
        n_spray = 0
        scram_sevs: list[float] = []
        non_scram_sevs: list[float] = []
        durations: list[float] = []
        extra_col_files = 0

        # Track per-variable activity & per-node earliest anomaly time across trajectories
        var_active_early_cnt: dict[str, int] = defaultdict(int)
        var_active_full_cnt: dict[str, int] = defaultdict(int)
        node_first_anom_times: dict[str, list[float]] = defaultdict(list)
        node_early_max_z: dict[str, list[float]] = defaultdict(list)
        node_full_active_cnt: dict[str, int] = defaultdict(int)
        node_early_active_cnt: dict[str, int] = defaultdict(int)
        traj_onset_times: list[float] = []

        for fpath in csv_files:
            sev = float(fpath.stem)
            tpath = txt_root / cls / f"{fpath.stem}Transient Report.txt"
            ev = parse_report_events(tpath)
            if ev["has_scram"]:
                n_scram += 1
                scram_sevs.append(sev)
            else:
                non_scram_sevs.append(sev)
            if ev["has_hpi"]:
                n_hpi += 1
            if ev["has_spray"]:
                n_spray += 1

            with fpath.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                hdr = next(reader)
                if len(hdr) != 97:
                    extra_col_files += 1
                idx_t = hdr.index("TIME")
                col_idx = [hdr.index(c) for c in base_cols]

                traj_var_early = [False] * len(base_cols)
                traj_var_full = [False] * len(base_cols)
                traj_node_first: dict[str, float] = {}
                traj_node_early_z: dict[str, float] = defaultdict(float)
                traj_first_t: float | None = None

                t_last = 0.0
                for row in reader:
                    if not row:
                        continue
                    t = float(row[idx_t])
                    t_last = t
                    ref_vals = norm_by_time.get(t, norm_last)
                    for k, ci in enumerate(col_idx):
                        v = float(row[ci])
                        diff = abs(v - ref_vals[k])
                        thr = max(col_scales[k] * rel_tol, abs_tol)
                        if diff > thr:
                            if traj_first_t is None:
                                traj_first_t = t
                            traj_var_full[k] = True
                            nid = VAR_TO_NODE[base_cols[k]]
                            if nid not in traj_node_first:
                                traj_node_first[nid] = t
                            # Early window: within 60s of actual trajectory onset (t <= onset + 50s)
                            if t <= traj_first_t + 50.0:
                                traj_var_early[k] = True
                                z = min(diff / thr, 1e6)
                                if z > traj_node_early_z[nid]:
                                    traj_node_early_z[nid] = z

                if traj_first_t is not None:
                    traj_onset_times.append(traj_first_t)
                durations.append(t_last)
                early_nodes_seen = set()
                full_nodes_seen = set()
                for k, c in enumerate(base_cols):
                    if traj_var_early[k]:
                        var_active_early_cnt[c] += 1
                        early_nodes_seen.add(VAR_TO_NODE[c])
                    if traj_var_full[k]:
                        var_active_full_cnt[c] += 1
                        full_nodes_seen.add(VAR_TO_NODE[c])
                for nid in early_nodes_seen:
                    node_early_active_cnt[nid] += 1
                for nid in full_nodes_seen:
                    node_full_active_cnt[nid] += 1
                for nid, ft in traj_node_first.items():
                    node_first_anom_times[nid].append(ft)
                for nid, zv in traj_node_early_z.items():
                    node_early_max_z[nid].append(zv)

        # Summarize per-node activation for this class
        node_profiles: dict[str, dict[str, object]] = {}
        active_nodes_early: list[str] = []
        active_nodes_full: list[str] = []
        for nid in node_ids:
            e_rate = node_early_active_cnt[nid] / n_files
            f_rate = node_full_active_cnt[nid] / n_files
            times = sorted(node_first_anom_times[nid])
            med_t = times[len(times) // 2] if times else None
            zvals = sorted(node_early_max_z[nid])
            med_log_z = round(math.log10(1.0 + zvals[len(zvals) // 2]), 2) if zvals else 0.0
            node_profiles[nid] = {
                "early_60s_rate": round(e_rate, 3),
                "full_rate": round(f_rate, 3),
                "median_first_anom_s": med_t,
                "early_intensity_log10": med_log_z,
            }
            if e_rate >= 0.5:
                active_nodes_early.append(nid)
                if cls != "Normal":
                    node_class_early[nid].add(cls)
            if f_rate >= 0.5:
                active_nodes_full.append(nid)
                if cls != "Normal":
                    node_class_full[nid].add(cls)

        # Variables active in >=50% of runs
        active_vars_early = sorted([c for c, cnt in var_active_early_cnt.items() if cnt / n_files >= 0.5])
        active_vars_full = sorted([c for c, cnt in var_active_full_cnt.items() if cnt / n_files >= 0.5])
        active_vars_early_noleak = [c for c in active_vars_early if c not in DIRECT_LEAK_VARS]

        meta = ACCIDENT_META[cls]
        sorted_onsets = sorted(traj_onset_times)
        med_onset = sorted_onsets[len(sorted_onsets) // 2] if sorted_onsets else None
        class_summaries[cls] = {
            "class": cls,
            "zh_name": meta["zh"],
            "category": meta["category"],
            "malf_id": meta["malf_id"],
            "entry_nodes": meta["entry_nodes"],
            "n_trajectories": n_files,
            "extra_100col_files": extra_col_files,
            "median_onset_s": med_onset,
            "min_duration_s": int(min(durations)),
            "max_duration_s": int(max(durations)),
            "scram_count": n_scram,
            "scram_rate": round(n_scram / n_files, 3),
            "hpi_rate": round(n_hpi / n_files, 3),
            "spray_rate": round(n_spray / n_files, 3),
            "regime_split": (
                f"Scram@sev[{int(min(scram_sevs))}..{int(max(scram_sevs))}] vs NoScram@[{int(min(non_scram_sevs))}..{int(max(non_scram_sevs))}]"
                if scram_sevs and non_scram_sevs
                else ("All Scram" if scram_sevs else "No Scram")
            ),
            "n_active_vars_early_60s": len(active_vars_early),
            "n_active_vars_early_noleak": len(active_vars_early_noleak),
            "n_active_vars_full": len(active_vars_full),
            "n_active_nodes_early_60s": len(active_nodes_early),
            "n_active_nodes_full": len(active_nodes_full),
            "active_nodes_early_60s": active_nodes_early,
            "active_nodes_full": active_nodes_full,
            "active_vars_early_noleak": active_vars_early_noleak,
            "node_profiles": node_profiles,
        }

    # Cross-class Jaccard overlap on early-60s ordinary (non-leak) active variable sets
    fault_classes = [c for c in sorted(class_summaries.keys()) if c != "Normal"]
    jaccard_early_vars: dict[str, dict[str, float]] = {}
    top_confusable_pairs: list[dict[str, object]] = []
    for i, c1 in enumerate(fault_classes):
        s1 = set(class_summaries[c1]["active_vars_early_noleak"])  # type: ignore[arg-type]
        jaccard_early_vars[c1] = {}
        for j, c2 in enumerate(fault_classes):
            s2 = set(class_summaries[c2]["active_vars_early_noleak"])  # type: ignore[arg-type]
            union = len(s1 | s2)
            jac = round(len(s1 & s2) / union, 3) if union > 0 else 0.0
            jaccard_early_vars[c1][c2] = jac
            if j > i and union > 0:
                top_confusable_pairs.append(
                    {
                        "pair": f"{c1} vs {c2}",
                        "c1": c1,
                        "c2": c2,
                        "jaccard_early_vars": jac,
                        "shared_vars": len(s1 & s2),
                        "union_vars": union,
                        "shared_nodes_early": len(
                            set(class_summaries[c1]["active_nodes_early_60s"])  # type: ignore[arg-type]
                            & set(class_summaries[c2]["active_nodes_early_60s"])  # type: ignore[arg-type]
                        ),
                    }
                )
    top_confusable_pairs.sort(key=lambda x: (-float(x["jaccard_early_vars"]), -int(x["shared_vars"])))

    # Attach global node activation stats
    for n in NODES:
        nid = str(n["id"])
        n["n_fault_classes_early"] = len(node_class_early[nid])
        n["n_fault_classes_full"] = len(node_class_full[nid])
        n["fault_classes_early"] = sorted(node_class_early[nid])

    # Export full_plant_graph_v1.json
    graph_out = {
        "graph_version": GRAPH_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "provenance": "Qi et al. (2022) Scientific Data 9:766 Figs. 1, 2, 4 + NPPAD 97-column CSV schema",
        "n_nodes": len(NODES),
        "n_edges": len(EDGES),
        "n_mapped_variables": len(VAR_TO_NODE),
        "nodes": NODES,
        "edges": EDGES,
        "variable_to_node": VAR_TO_NODE,
        "direct_leak_variables": sorted(DIRECT_LEAK_VARS),
    }
    (PROCESSED_DIR / "full_plant_graph_v1.json").write_text(
        json.dumps(graph_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Export dataset_complexity_summary.json
    complexity_out = {
        "graph_version": GRAPH_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "total_classes": len(class_summaries),
        "total_trajectories": total_trajs,
        "variable_power_scenarios": 12,
        "n_nodes": len(NODES),
        "n_edges": len(EDGES),
        "n_base_variables": len(base_cols),
        "classes": class_summaries,
        "top_confusable_pairs_early_60s": top_confusable_pairs[:15],
        "jaccard_early_vars": jaccard_early_vars,
    }
    (OUTPUT_DIR / "dataset_complexity_summary.json").write_text(
        json.dumps(complexity_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[OK] Built full-plant graph: {len(NODES)} nodes, {len(EDGES)} directed edges, {len(VAR_TO_NODE)}/96 variables mapped.")
    print(f"[OK] Audited {total_trajs} trajectories across {len(class_summaries)} classes.\n")
    print(f"{'Class':7s} {'N':>4s} {'Vars60s':>7s} {'VarsFull':>8s} {'Nodes60s':>8s} {'NodesFull':>9s} {'Scram%':>7s} {'HPI%':>6s} {'Regime'}")
    for cls, info in class_summaries.items():
        print(
            f"{cls:7s} {info['n_trajectories']:4d} {info['n_active_vars_early_noleak']:7d} "
            f"{info['n_active_vars_full']:8d} {info['n_active_nodes_early_60s']:8d} "
            f"{info['n_active_nodes_full']:9d} {info['scram_rate']*100:6.1f}% "
            f"{info['hpi_rate']*100:5.1f}% {info['regime_split']}"
        )
    print("\nTop-8 Early-60s Subgraph Overlap Pairs (Jaccard on ordinary non-leak variables):")
    for p in top_confusable_pairs[:8]:
        print(f"  {p['pair']:18s} | Jaccard={p['jaccard_early_vars']:.3f} ({p['shared_vars']}/{p['union_vars']} vars, {p['shared_nodes_early']} shared nodes)")


if __name__ == "__main__":
    main()
