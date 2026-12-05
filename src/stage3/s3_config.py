"""Stage 3.0 frozen configuration: 96-to-70 variable construction rules,
CCPG v1.2 decoupled region mapping, MFM functional role taxonomy,
zero-leakage observable boundary bridges, and dual-track variable-level
ground-truth registry.

Strictly inherits Stage 2.1 zero-leakage splits (`train_533 / dev_180 / test_178`)
and 70-variable ordinary instrumentation whitelist (`0` forbidden leak columns).

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_NPPAD_DIR = ROOT_DIR / "data" / "raw" / "NPPAD"
STAGE2_PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "stage2"
STAGE3_PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "stage3"
STAGE3_OUTPUTS_DIR = ROOT_DIR / "outputs" / "stage3"
VAR96_GRAPH_PATH = ROOT_DIR / "data" / "processed" / "variable_causal_graph_96_v1.json"

STAGE3_PROTOCOL_VERSION = "stage3.0-v1.0"
VAR70_GRAPH_VERSION = "pctran-3loop-var70-zero-leak-v1.0"

# Exact 10 forbidden variables partitioned into 5 direct break flows + 5 derived leak integrators/enthalpy
FORBIDDEN_DIRECT_LEAK_5: dict[str, str] = {
    "WTRA": "SG-A 传热管破口直测泄漏流量（仿真内部量，真实常规仪表不可直接测得）",
    "WTRB": "SG-B 传热管破口直测泄漏流量（仿真内部量）",
    "WLR": "一回路主冷却剂 LOCA 破口直测流量（仿真内部量）",
    "WBK": "进入安全壳的破口总直测流量（仿真内部量）",
    "WFLB": "主给水管线破口直测流量（仿真内部量）",
}

FORBIDDEN_DERIVED_LEAK_5: dict[str, str] = {
    "MBK": "破口累计质量积分（由 WBK 积分派生）",
    "EBK": "破口累计能量积分（由 WBK/HLW 积分派生）",
    "HLW": "一回路破口流体比焓（仅在破口模型内部定义）",
    "SGLK": "蒸汽发生器累计总泄漏质量（由 WTRA/WTRB 积分派生）",
    "RBLK": "安全壳累计总外泄质量（由安全壳泄漏模型积分派生）",
}

# Exact 16 strictly constant variables in train_533 main window (110..160 s, train_post_dev_max == 0.0)
CONSTANT_SEVERE_ACCIDENT_10: dict[str, str] = {
    "FRCL": "包壳破损份额（早期 60s 恒为 0，仅严重事故后段激活）",
    "FRZR": "锆水氧化份额（早期 60s 恒为 0，严重事故量）",
    "TSLP": "堆芯支承板温度（早期 60s 恒为 50.0，严重事故量）",
    "TDBR": "熔融物碎片温度（早期 60s 恒为 50.0，严重事故量）",
    "MDBR": "熔融物碎片质量（早期 60s 恒为 0，严重事故量）",
    "MCRT": "堆芯熔融物质量（早期 60s 恒为 0，严重事故量）",
    "TCRT": "堆芯熔融物温度（早期 60s 恒为 50.0，严重事故量）",
    "MGAS": "堆芯-混凝土相互作用产气质量（早期 60s 恒为 0，严重事故量）",
    "MH2": "安全壳氢气质量（早期 60s 恒为 0，严重事故量）",
    "CNH2": "安全壳氢气浓度（早期 60s 恒为 0，严重事故量）",
}

CONSTANT_LATE_OR_INACTIVE_6: dict[str, str] = {
    "WUP": "稳压器泄压/波动阀流量（train_533 早期 60s 恒为 0）",
    "QRHR": "余热排出系统换热量（train_533 早期 60s 恒为 0，仅停堆冷却后段投入）",
    "LVCR": "堆芯液位（train_533 早期 60s 恒为 7.9249 m，无早期偏离）",
    "QFCL": "安全壳风机冷却器换热量（train_533 早期 60s 恒为 0）",
    "WCFT": "安注箱（蓄压器）注入流量（train_533 早期 60s 恒为 0，仅低压大破口后段投入）",
    "WLPI": "低压安注流量（train_533 早期 60s 恒为 0，仅失压后段投入）",
}

# CCPG Table A1 radiation decoupling overrides (applied consistently with Stage 2 E3.1/E5/E5.1)
CCPG_REGION_OVERRIDES: dict[str, str] = {
    "RM1": "RAD_ENV",
    "RM2": "RAD_ENV",
    "RM3": "RAD_ENV",
}

# MFM functional role classification over the 70 retained ordinary variables
MFM_COMPENSATORY_ACTUATORS: frozenset[str] = frozenset({"WCHG", "WHPI", "WECS", "WSPY", "WCSP", "HTR"})
MFM_RELIEF_VALVE_GUARDS: frozenset[str] = frozenset({"WRLA", "WRLB"})
MFM_RADIATION_MONITORS: frozenset[str] = frozenset(
    {"RM1", "RM2", "RM3", "RM4", "STRB", "STSG", "STTB", "DTHY", "DWB"}
)
MFM_PRIMARY_ACTIVITY_VARS: frozenset[str] = frozenset({"RC87", "RC131"})
MFM_ADJUSTER_PROCESS_VARS: frozenset[str] = frozenset({"P", "LVPZ", "HUP", "TSAT"})
MFM_TRIP_INTERLOCK_VARS: frozenset[str] = frozenset({"TBLD"})

# Explicit zero-leak observable boundary bridges replacing pathways severed when
# removing forbidden leak flows (WTRA/WTRB/WLR/WBK/EBK) and constant WUP.
# Stored in a dedicated edge layer (`stage3_zero_leak_bridge`) for full auditability.
STAGE3_ZERO_LEAK_BRIDGE_EDGES: tuple[tuple[str, str, str, str], ...] = (
    # Eliminates the single isolated node HUP (severed from constant WUP and forbidden EBK)
    ("P", "HUP", "thermodynamic_state", "PRZR pressure governs saturated steam-space enthalpy HUP (replaces WUP->HUP)"),
    # Replaces WTRA/WTRB -> RM2/RM3 severed by removing direct SGTR leak flows (CCPG Table A4)
    ("NSGA", "RM2", "sgtr_observable_rad_bridge", "SG-A secondary level anomaly bridges primary-to-secondary leakage to steam monitor RM2"),
    ("NSGA", "RM3", "sgtr_observable_rad_bridge", "SG-A secondary level anomaly bridges primary-to-secondary leakage to condenser monitor RM3"),
    ("LSGA", "RM3", "sgtr_observable_rad_bridge", "SG-A wide-range level anomaly bridges SG-A boundary breach to RM3"),
    ("NSGB", "RM2", "sgtr_observable_rad_bridge", "SG-B secondary level anomaly bridges primary-to-secondary leakage to steam monitor RM2"),
    ("NSGB", "RM3", "sgtr_observable_rad_bridge", "SG-B secondary level anomaly bridges primary-to-secondary leakage to condenser monitor RM3"),
    ("LSGB", "RM3", "sgtr_observable_rad_bridge", "SG-B wide-range level anomaly bridges SG-B boundary breach to RM3"),
    # Replaces WLR -> WBK -> {PRB, TRB, RM1} severed by removing direct LOCA break flows
    ("VOL", "PRB", "loca_observable_cont_bridge", "Primary coolant volume loss discharges mass/energy that pressurizes containment PRB"),
    ("VOL", "TRB", "loca_observable_cont_bridge", "Primary coolant volume loss discharges steam that heats containment atmosphere TRB"),
    ("VOL", "RM1", "loca_observable_rad_bridge", "Primary coolant volume loss releases airborne activity to containment monitor RM1"),
)

# Frozen dual-track variable-level ground truth per accident class
# Verified strictly against PCTRAN physical mechanisms + train/dev onset signatures (zero test peeking).
VAR70_ROOT_TRUTH_REGISTRY: dict[str, dict[str, object]] = {
    # --- 9 Stage 2/3 Main Evaluation Classes (891 trajectories, test_178) ---
    "RW": {
        "tier": "included_main",
        "source_region": "CORE",
        "root_var_set": ["RHRD", "RH"],
        "strict_single_var": "RHRD",
        "physical_basis": "PCTRAN Malfunction #12 (+%): control rod withdrawal directly injects rod reactivity RHRD -> total reactivity RH.",
    },
    "RI": {
        "tier": "included_main",
        "source_region": "CORE",
        "root_var_set": ["RHRD", "RH"],
        "strict_single_var": "RHRD",
        "physical_basis": "PCTRAN Malfunction #12 (-%): inadvertent rod insertion directly changes rod reactivity RHRD -> total reactivity RH.",
    },
    "LLB": {
        "tier": "included_main",
        "source_region": "CVCS",
        "root_var_set": ["WLD"],
        "strict_single_var": "WLD",
        "physical_basis": "PCTRAN Malfunction #20: letdown line break directly spikes letdown flow WLD (non-compensatory process flow).",
    },
    "LR": {
        "tier": "included_main",
        "source_region": "TURB_COND",
        "root_var_set": ["TBLD"],
        "strict_single_var": "TBLD",
        "physical_basis": "PCTRAN Malfunction #15: load rejection directly drops turbine load TBLD at injection.",
    },
    "SLBIC": {
        "tier": "included_main",
        "source_region": "ST_A",
        "root_var_set": ["WSTA"],
        "strict_single_var": "WSTA",
        "physical_basis": "PCTRAN Malfunction #3: Loop A steam line break inside containment directly surges steam flow WSTA.",
    },
    "LOCA": {
        "tier": "included_main",
        "source_region": "RCS_BULK",
        "root_var_set": ["VOL", "VOID"],
        "strict_single_var": "VOL",
        "physical_basis": "PCTRAN Malfunction #1 (Hot-leg LOCA, V1 lumped): without forbidden WLR/WBK, direct primary inventory loss is VOL/VOID.",
    },
    "LOCAC": {
        "tier": "included_main",
        "source_region": "RCS_BULK",
        "root_var_set": ["VOL", "VOID"],
        "strict_single_var": "VOL",
        "physical_basis": "PCTRAN Malfunction #2 (Cold-leg LOCA, V1 lumped): without forbidden WLR/WBK, direct primary inventory loss is VOL/VOID.",
    },
    "SGATR": {
        "tier": "included_main",
        "source_region": "SG_A",
        "root_var_set": ["NSGA", "LSGA", "PSGA"],
        "strict_single_var": "NSGA",
        "physical_basis": "PCTRAN Malfunction #10: without forbidden WTRA, direct observable SG-A secondary boundary cues are narrow/wide level & pressure (NSGA, LSGA, PSGA).",
    },
    "SGBTR": {
        "tier": "included_main",
        "source_region": "SG_B",
        "root_var_set": ["NSGB", "LSGB", "PSGB"],
        "strict_single_var": "NSGB",
        "physical_basis": "PCTRAN Malfunction #11: without forbidden WTRB, direct observable SG-B secondary boundary cues are narrow/wide level & pressure (NSGB, LSGB, PSGB).",
    },
    # --- 3 Separately Registered Reference Classes (from Reference Slide 11-class list) ---
    "LOF": {
        "tier": "registered_separately",
        "source_region": "CL_A",
        "root_var_set": ["WRCA", "RRCA"],
        "strict_single_var": "WRCA",
        "physical_basis": "PCTRAN Malfunction #7 (N=1): Loop A RCP locked rotor directly drops WRCA and flow ratio RRCA.",
    },
    "TT": {
        "tier": "registered_separately",
        "source_region": "TURB_COND",
        "root_var_set": ["TBLD"],
        "strict_single_var": "TBLD",
        "physical_basis": "PCTRAN Malfunction #9 (N=1, anchor=10s, no pre-fault segment): turbine trip drops TBLD 100->0.",
    },
    "FLB": {
        "tier": "registered_separately",
        "source_region": "AMBIGUOUS_FW_VS_CONT",
        "root_var_set": ["WFWA", "WFWB"],
        "strict_single_var": "WFWB",
        "physical_basis": "PCTRAN Malfunction #13 (N=100): without forbidden WFLB/WBK, WFWA/WFWB have ZERO change in early 110-160s; audited in S3.3 counterfactual.",
    },
}


def classify_mfm_variable_role(var_name: str) -> str:
    """Assign a single deterministic MFM engineering role to each retained 70-var channel."""
    if var_name in MFM_COMPENSATORY_ACTUATORS:
        return "compensatory_actuator"
    if var_name in MFM_RELIEF_VALVE_GUARDS:
        return "relief_valve_guard"
    if var_name in MFM_RADIATION_MONITORS:
        return "radiation_env_monitor"
    if var_name in MFM_PRIMARY_ACTIVITY_VARS:
        return "primary_coolant_activity"
    if var_name in MFM_ADJUSTER_PROCESS_VARS:
        return "adjuster_process_state"
    if var_name in MFM_TRIP_INTERLOCK_VARS:
        return "load_and_trip_interlock"
    return "ordinary_process_state"
