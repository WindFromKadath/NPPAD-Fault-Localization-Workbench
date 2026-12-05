"""Stage 2.1 frozen configuration: 18-class audit rules, 18-region single-source
mapping, anti-leakage variable whitelist, and split/scaling protocol.

Strictly aligns with:
  - docs/stage2/README.md (Stage 2 multi-scenario 5-step ablation protocol)
  - src/graph/build_full_plant_graph.py (18-region full-plant physical graph v1.1)
  - src/stage1/ (Stage 1 regression set inheritance & zero-leakage guarantees)

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_NPPAD_DIR = ROOT_DIR / "data" / "raw" / "NPPAD"
STAGE1_PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "stage1"
STAGE2_PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "stage2"
STAGE2_OUTPUTS_DIR = ROOT_DIR / "outputs" / "stage2"
FULL_PLANT_GRAPH_PATH = ROOT_DIR / "data" / "processed" / "full_plant_graph_v1.json"

UPSTREAM_COMMIT = "a8d54ed0ed2c037bd39938d51f46c8f0df94b002"
STAGE2_PROTOCOL_VERSION = "stage2.1-v1.0"
STAGE2_SPLIT_VERSION = "stage2-multiscenario-split-v1.0"
STAGE2_GRAPH_VERSION = "pctran-3loop-full-plant-v1.1"
RANDOM_SEED = 20261205

SAMPLING_DT_S = 10.0
MAIN_WINDOW_POINTS = 6   # anchor .. anchor + 50 s
EARLY_WINDOW_POINTS = 3  # anchor .. anchor + 20 s
PRE_FAULT_OFFSET_S = 10.0  # t_pre = anchor - 10 s (e.g., 100.0 s for 110.0 s anchor)

# Pre-registered E2 standardized exceedance threshold grid (selected on dev only)
E2_THRESHOLD_GRID: tuple[float, ...] = (3.0, 5.0, 10.0, 20.0, 50.0)

# Strictly forbidden fields: direct fault/leak/break simulation flows, integrated
# break mass/energy, break enthalpy, and extra non-uniform columns.
FORBIDDEN_DIRECT_LEAK_AND_DERIVED: dict[str, str] = {
    "WTRA": "direct_leak_flow_sg_a",
    "WTRB": "direct_leak_flow_sg_b",
    "WLR": "direct_break_flow_rcs_loca",
    "WBK": "direct_break_flow_entering_containment",
    "WFLB": "direct_break_flow_feedwater_line",
    "MBK": "derived_integrated_break_mass",
    "EBK": "derived_integrated_break_energy",
    "HLW": "derived_rcs_break_specific_enthalpy",
    "SGLK": "derived_total_sg_leakage_mass",
    "RBLK": "derived_total_containment_leakage_mass",
}

FORBIDDEN_META_AND_NONUNIFORM: dict[str, str] = {
    "TIME": "simulation_clock_meta",
    "WPCS": "nonuniform_extra_column_only_in_SLBIC_1_25",
    "WPMU": "nonuniform_extra_column_only_in_SLBIC_1_25",
    "WPFW": "nonuniform_extra_column_only_in_SLBIC_1_25",
}

# Fixed PCTRAN Fig. 2 geometric loop scaling (1x Loop A vs 2x Lumped Loop B vs 3-loop Core)
LOOP_SCALE_DIVISOR: dict[str, float] = {
    "WRCA": 1.0,
    "WRCB": 2.0,
    "WFWA": 1.0,
    "WFWB": 2.0,
    "WSTA": 1.0,
    "WSTB": 2.0,
    "QMGA": 1.0,
    "QMGB": 2.0,
    "WRLA": 1.0,
    "WRLB": 2.0,
    "QMWT": 3.0,
}

# 18-class Stage 2.1.1 inclusion & single-source label registry
# Every source region is empirically verified from CSV transients + PCTRAN Figs. 2 & 4.
SCENARIO_REGISTRY: dict[str, dict[str, object]] = {
    # --- Tier A: Included in Stage 2 Multi-Scenario Single-Source Hit@1 (9 classes -> 7 regions) ---
    "SGATR": {
        "tier": "included_main",
        "source_region": "SG_A",
        "expected_malf_id": 10,
        "anchor_time_s": 110.0,
        "group_prefix": "sgtr_sev",
        "evidence": "PCTRAN Malfunction #10; WTRA>0@110s; Stage 1 verified A-side SG pressure/level/feedwater response.",
    },
    "SGBTR": {
        "tier": "included_main",
        "source_region": "SG_B",
        "expected_malf_id": 11,
        "anchor_time_s": 110.0,
        "group_prefix": "sgtr_sev",
        "evidence": "PCTRAN Malfunction #11; WTRB>0@110s; Stage 1 verified B-side (2x lumped) SG response.",
    },
    "SLBIC": {
        "tier": "included_main",
        "source_region": "ST_A",
        "expected_malf_id": 3,
        "anchor_time_s": 110.0,
        "group_prefix": "slbic_sev",
        "evidence": "PCTRAN Malfunction #3; empirical A/B check shows WSTA +208.5 vs WSTB -20.1, PSGA -2.46 vs PSGB +0.01 (Loop A steam line break).",
    },
    "LLB": {
        "tier": "included_main",
        "source_region": "CVCS",
        "expected_malf_id": 20,
        "anchor_time_s": 110.0,
        "group_prefix": "llb_sev",
        "evidence": "PCTRAN Malfunction #20; WLD (+10.7 t/h) and WCHG jump immediately at 110s with aux building RM4 rise.",
    },
    "LR": {
        "tier": "included_main",
        "source_region": "TURB_COND",
        "expected_malf_id": 15,
        "anchor_time_s": 110.0,
        "group_prefix": "lr_sev",
        "evidence": "PCTRAN Malfunction #15; TBLD drops immediately at 110s (-39% to -50%), driving symmetric secondary/primary transient.",
    },
    "RW": {
        "tier": "included_main",
        "source_region": "CORE",
        "expected_malf_id": 12,
        "anchor_time_s": 110.0,
        "group_prefix": "rod_sev",
        "evidence": "PCTRAN Malfunction #12 (+%); positive reactivity insertion in core driving PWNT/PWR/RHRD; note 97/100 scram <=110s (E4 window too short).",
    },
    "RI": {
        "tier": "included_main",
        "source_region": "CORE",
        "expected_malf_id": 12,
        "anchor_time_s": 110.0,
        "group_prefix": "rod_sev",
        "evidence": "PCTRAN Malfunction #12 (-%); negative rod reactivity insertion in core (RHRD/PWR drop at 110s); 18 runs (-100..-83) truncated at 11 rows excluded.",
    },
    "LOCA": {
        "tier": "included_main",
        "source_region": "RCS_BULK",
        "expected_malf_id": 1,
        "anchor_time_s": 110.0,
        "group_prefix": "loca_sev",
        "evidence": "PCTRAN Malfunction #1 (Hot-leg LOCA); PCTRAN Fig. 4 lumps RCS into V1 (THA==THB, TCA==TCB symmetric), so observable single-source region is RCS_BULK.",
    },
    "LOCAC": {
        "tier": "included_main",
        "source_region": "RCS_BULK",
        "expected_malf_id": 2,
        "anchor_time_s": 110.0,
        "group_prefix": "loca_sev",
        "evidence": "PCTRAN Malfunction #2 (Cold-leg LOCA); PCTRAN Fig. 4 lumps RCS into V1 (A/B thermal-hydraulically symmetric), mapped to RCS_BULK.",
    },
    # --- Tier B: Registered Separately (ambiguous source/affected zone, weak signal, single-run, or multi-source) ---
    "FLB": {
        "tier": "registered_separately",
        "source_region": "AMBIGUOUS_FW_VS_CONT",
        "expected_malf_id": 13,
        "anchor_time_s": 110.0,
        "group_prefix": "flb_sev",
        "evidence": "Excluded from main Hit@1: in 110-160s, removing forbidden WFLB/WBK leaves ZERO change in WFWA/WFWB/LSGA/LSGB; only CONT (PRB) rises until 222s spray/scram. Source (FW) vs affected (CONT) indistinguishable.",
    },
    "SLBOC": {
        "tier": "registered_separately",
        "source_region": "UNOBSERVABLE_TH_SLBOC",
        "expected_malf_id": 4,
        "anchor_time_s": 110.0,
        "group_prefix": "slboc_sev",
        "evidence": "Excluded from main Hit@1: zero thermal-hydraulic deviation across all 100 runs in 110-160s and full transient; only minor shared RM3 fluctuation.",
    },
    "LOF": {
        "tier": "registered_separately",
        "source_region": "CL_A",
        "expected_malf_id": 7,
        "anchor_time_s": 110.0,
        "group_prefix": "lof_single",
        "evidence": "Clear Loop A RCP locked rotor (WRCA -18115 vs WRCB +4235), but N=1 single trajectory cannot form independent train/dev/test splits; retained as single-run reference.",
    },
    "TT": {
        "tier": "registered_separately",
        "source_region": "TURB_COND",
        "expected_malf_id": 9,
        "anchor_time_s": 10.0,
        "group_prefix": "tt_single",
        "evidence": "Clear turbine trip at 0.5s (0s delay, anchor 10s), but N=1 single trajectory cannot form independent train/dev/test splits; retained as single-run reference.",
    },
    "LACP": {
        "tier": "registered_separately",
        "source_region": "MULTI_SOURCE_POWER_LOSS",
        "expected_malf_id": 6,
        "anchor_time_s": 110.0,
        "group_prefix": "lacp_single",
        "evidence": "Multi-entry concurrent event (simultaneous loss of CL_A/CL_B RCPs, FW_A/FW_B pumps, and TURB_COND) plus N=1; not a single-source localization target.",
    },
    # --- Tier C: Excluded (zero-perturbation silent trajectories or anomalous steady-state) ---
    "MD": {
        "tier": "excluded_silent_or_anomalous",
        "source_region": "NONE_SILENT",
        "expected_malf_id": 14,
        "anchor_time_s": None,
        "group_prefix": "md_silent",
        "evidence": "Excluded: all 100 runs exhibit zero deviation (0/96 variables, PPM constant) relative to undisturbed IC #1 steady state.",
    },
    "ATWS": {
        "tier": "excluded_silent_or_anomalous",
        "source_region": "NONE_SILENT",
        "expected_malf_id": 8,
        "anchor_time_s": None,
        "group_prefix": "atws_silent",
        "evidence": "Excluded: N=1 zero-perturbation steady-state run (no superimposed transient); serves as undisturbed IC #1 steady-state reference.",
    },
    "SP": {
        "tier": "excluded_silent_or_anomalous",
        "source_region": "NONE_SILENT",
        "expected_malf_id": 5,
        "anchor_time_s": None,
        "group_prefix": "sp_silent",
        "evidence": "Excluded: N=1 zero-perturbation steady-state run (MH2=0 at normal power).",
    },
    "Normal": {
        "tier": "excluded_silent_or_anomalous",
        "source_region": "NONE_ANOMALOUS_NORMAL",
        "expected_malf_id": None,
        "anchor_time_s": None,
        "group_prefix": "normal_anom",
        "evidence": "Excluded: Normal/1Transient Report.txt closes FWIV #4 at t=0.0s and opens relief valves at 299.5s; not a clean steady-state or single-source fault.",
    },
}
