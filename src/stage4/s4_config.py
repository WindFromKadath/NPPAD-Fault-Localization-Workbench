"""Stage 4.0 frozen configuration: full 100-item NPPAD measurement observability
classification, 86-variable zero-leakage online pool (active_70 + late_safety_6 +
severe_accident_10), traceable minimal process-prior region interfaces, and
evidence-grounded candidate edge audit rules.

Zero third-party dependencies (runs via `uv run --locked python`).
"""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_NPPAD_DIR = ROOT_DIR / "data" / "raw" / "NPPAD"
RAW_NPPAD_README = RAW_NPPAD_DIR / "README.md"
STAGE2_PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "stage2"
STAGE3_PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "stage3"
STAGE4_PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "stage4"
STAGE4_OUTPUTS_DIR = ROOT_DIR / "outputs" / "stage4"

STAGE4_PROTOCOL_VERSION = "stage4.0-v1.0"
UPSTREAM_NPPAD_COMMIT = "a8d54ed0ed2c037bd39938d51f46c8f0df94b002"

# Exact 10 excluded non-observable / leakage variables, split into 3 forensic subtypes
FORBIDDEN_DIRECT_BREAK_6: dict[str, str] = {
    "WTRA": "Table 2 ID 32 (Flow SG A tube leak): 破口截面直测流，现实不可测；全库仅 SGATR 100/100 非零，直接泄露类别标签",
    "WTRB": "Table 2 ID 33 (Flow SG B tube leak): 破口截面直测流，现实不可测；全库仅 SGBTR 110/110 非零，直接泄露类别标签",
    "WLR": "Table 2 ID 18 (Flow RCS leak): 一回路破口直测流（Qi et al. Fig. 4 控制体流出项），现实不可测；全库仅 LOCA/LOCAC 非零",
    "WFLB": "Table 2 ID 97 (Flow FW Line Break): 给水管破口直测流，现实不可测；全库仅 FLB 100/100 非零，S3.3 实测放回即虚高至 1.00",
    "WBK": "Table 2 ID 46 (Flow Total break entering RB): 进安全壳破口总质量流，仿真内部汇总项；全库仅 LOCA/LOCAC/SLBIC/FLB 四个壳内破口类非零",
    "MBK": "Table 2 ID 83 (Integrated Break Flow): 破口累计喷放总质量 (∫WBK dt)，现实不可测；激活集合与 WBK 100% 重合",
}

FORBIDDEN_PREFAULT_LEAK_1: dict[str, str] = {
    "HLW": "Table 2 ID 21 (Spec Enthalpy RCS leak): 一回路破口流体比焓，无破口时现实无此传感器；实测 LOCA 在 t=10 s（事故注入前 90 秒）即跳至热段比焓 1501 kJ/kg，构成事前配置标签泄漏",
}

FORBIDDEN_SIM_INTEGRATOR_3: dict[str, str] = {
    "EBK": "Table 2 ID 84 (Integrated Break Energy): 破口累计能量积分，现实无对应仪表；全库 18 类全时段恒 0.0",
    "RBLK": "Table 2 ID 75 (Mass Total Leakage out of RB): 安全壳累计外泄质量积分，现实无法给整座安全壳称重；连 Normal 正常工况均随时间从 0.67 线性爬升至 4015 kg",
    "SGLK": "Table 2 ID 76 (Mass Total Leakage out of SGs): SG 累计外泄质量积分（非瞬时流量表），实测在 SGATR/SGBTR 为 0 而长时间 Normal/LR 持续累加",
}

FORBIDDEN_LEAK_10: dict[str, tuple[str, str]] = {
    **{k: ("forbidden_direct_break_6", v) for k, v in FORBIDDEN_DIRECT_BREAK_6.items()},
    **{k: ("forbidden_prefault_leak_1", v) for k, v in FORBIDDEN_PREFAULT_LEAK_1.items()},
    **{k: ("forbidden_sim_integrator_3", v) for k, v in FORBIDDEN_SIM_INTEGRATOR_3.items()},
}

NONUNIFORM_3: dict[str, dict[str, str]] = {
    "WPCS": {
        "nppad_label": "Non-uniform column present only in SLBIC/1..25.csv (PCS/process spray flow export artifact)",
        "physical_quantity": "mass_flow",
        "unit": "t/hr",
        "region_id": "UNMAPPED_NONUNIFORM",
        "side": "shared",
        "evidence_source": "Direct CSV header audit: SLBIC/1..25.csv (100 cols) vs SLBIC/26..101.csv & Normal/1.csv (97 cols)",
    },
    "WPMU": {
        "nppad_label": "Non-uniform column present only in SLBIC/1..25.csv (makeup flow export artifact)",
        "physical_quantity": "mass_flow",
        "unit": "t/hr",
        "region_id": "UNMAPPED_NONUNIFORM",
        "side": "shared",
        "evidence_source": "Direct CSV header audit: SLBIC/1..25.csv (100 cols) vs SLBIC/26..101.csv & Normal/1.csv (97 cols)",
    },
    "WPFW": {
        "nppad_label": "Non-uniform column present only in SLBIC/1..25.csv (auxiliary feedwater export artifact)",
        "physical_quantity": "mass_flow",
        "unit": "t/hr",
        "region_id": "UNMAPPED_NONUNIFORM",
        "side": "shared",
        "evidence_source": "Direct CSV header audit: SLBIC/1..25.csv (100 cols) vs SLBIC/26..101.csv & Normal/1.csv (97 cols)",
    },
}

LATE_SAFETY_6: frozenset[str] = frozenset({"WUP", "QRHR", "LVCR", "QFCL", "WCFT", "WLPI"})
SEVERE_ACCIDENT_10: frozenset[str] = frozenset(
    {"FRCL", "FRZR", "TSLP", "TDBR", "MDBR", "MCRT", "TCRT", "MGAS", "MH2", "CNH2"}
)

# Shared downstream radiation & offsite dose monitoring semantics (known from plant instrumentation design)
SHARED_MONITORING_TARGETS: dict[str, str] = {
    "RM1": "shared_containment_atmosphere:CONT",
    "RM2": "shared_secondary_steam_header:ST_A|ST_B|SG_A|SG_B",
    "RM3": "shared_condenser_offgas:TURB_COND|SG_A|SG_B",
    "RM4": "shared_aux_building_air:CVCS",
    "STRB": "shared_containment_offsite_release:CONT->RAD_ENV",
    "STSG": "shared_sg_valve_offsite_release:ST_A|ST_B->RAD_ENV",
    "STTB": "shared_condenser_offsite_release:TURB_COND->RAD_ENV",
    "DTHY": "shared_eab_offsite_dose:RAD_ENV",
    "DWB": "shared_eab_offsite_dose:RAD_ENV",
}

PASSIVE_RAD_MONITORS: frozenset[str] = frozenset({"RM1", "RM2", "RM3", "RM4", "STRB", "STSG", "STTB"})
OFFSITE_DOSE_VARS: frozenset[str] = frozenset({"DTHY", "DWB"})
ALL_RAD_ENV_PASSIVE: frozenset[str] = PASSIVE_RAD_MONITORS | OFFSITE_DOSE_VARS

SEVERE_CAVITY_SINKS: frozenset[str] = frozenset({"MDBR", "MCRT", "TCRT", "MGAS", "TDBR", "MH2", "CNH2"})

# Isolated opposite-side branch pairs with NO direct physical pipe between A-side and B-side
# (Qi et al. 2022 Fig. 2: A-loop and B-loop only couple via CORE, TURB_COND, or shared RAD_ENV)
ISOLATED_OPPOSITE_SIDE_REGION_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("HL_A", "HL_B"), ("HL_B", "HL_A"),
        ("CL_A", "CL_B"), ("CL_B", "CL_A"),
        ("SG_A", "SG_B"), ("SG_B", "SG_A"),
        ("FW_A", "FW_B"), ("FW_B", "FW_A"),
        ("ST_A", "ST_B"), ("ST_B", "ST_A"),
        ("HL_A", "SG_B"), ("SG_B", "HL_A"), ("HL_B", "SG_A"), ("SG_A", "HL_B"),
        ("SG_A", "CL_B"), ("CL_B", "SG_A"), ("SG_B", "CL_A"), ("CL_A", "SG_B"),
        ("FW_A", "SG_B"), ("SG_B", "FW_A"), ("FW_B", "SG_A"), ("SG_A", "FW_B"),
        ("SG_A", "ST_B"), ("ST_B", "SG_A"), ("SG_B", "ST_A"), ("ST_A", "SG_B"),
        ("HL_A", "CL_B"), ("CL_B", "HL_A"), ("HL_B", "CL_A"), ("CL_A", "HL_B"),
        ("FW_A", "ST_B"), ("ST_B", "FW_A"), ("FW_B", "ST_A"), ("ST_A", "FW_B"),
    }
)

# Traceable region-level process interfaces grounded in Qi et al. (2022) Fig. 1 / Fig. 2 / Fig. 4
# Explicitly separates:
#   1. confirmed_normal_interface (normal process flow, heat transfer, pressure coupling, feedback, normal release monitoring)
#   2. accident_hypothesis (breach/leakage pathways active only under specific accident mechanisms)
#   3. severe_accident_interface (core-melt / cavity interaction pathways active only in severe accidents)
REGION_INTERFACES: list[dict[str, str]] = [
    # --- 1A. Primary Loop A & B Forward Coolant Circulation (Qi et al. Fig. 2) ---
    {
        "interface_id": "IF_001", "source_region": "CORE", "target_region": "HL_A",
        "medium_or_action_type": "primary_coolant_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2 (PCTRAN 3-Loop Main Interface): RPV outlet -> Hot Leg A",
        "notes": "堆芯加热后冷却剂进入 A 环路热段",
    },
    {
        "interface_id": "IF_002", "source_region": "HL_A", "target_region": "SG_A",
        "medium_or_action_type": "heat_transfer_and_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2 & Fig. 4: Hot Leg A -> SG-A primary tube side",
        "notes": "热段 A 高温冷却剂进入 SG-A 传热管向二次侧传热",
    },
    {
        "interface_id": "IF_003", "source_region": "SG_A", "target_region": "CL_A",
        "medium_or_action_type": "primary_coolant_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: SG-A outlet -> Cold Leg A / RCP-A",
        "notes": "SG-A 冷却后一回路水流出至冷段 A 与主泵 A",
    },
    {
        "interface_id": "IF_004", "source_region": "CL_A", "target_region": "CORE",
        "medium_or_action_type": "primary_coolant_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: Cold Leg A / RCP-A -> RPV inlet",
        "notes": "主泵 A 驱动冷段水返回堆芯",
    },
    {
        "interface_id": "IF_005", "source_region": "CORE", "target_region": "HL_B",
        "medium_or_action_type": "primary_coolant_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: RPV outlet -> lumped 2x Hot Leg B",
        "notes": "堆芯出口进入集总双环路热段 B",
    },
    {
        "interface_id": "IF_006", "source_region": "HL_B", "target_region": "SG_B",
        "medium_or_action_type": "heat_transfer_and_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2 & Fig. 4: Hot Leg B -> lumped 2x SG-B",
        "notes": "热段 B 冷却剂进入集总双环路 SG-B",
    },
    {
        "interface_id": "IF_007", "source_region": "SG_B", "target_region": "CL_B",
        "medium_or_action_type": "primary_coolant_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: SG-B outlet -> lumped 2x Cold Leg B / RCP-B",
        "notes": "SG-B 出口返回冷段 B 与主泵 B",
    },
    {
        "interface_id": "IF_008", "source_region": "CL_B", "target_region": "CORE",
        "medium_or_action_type": "primary_coolant_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: Cold Leg B / RCP-B -> RPV inlet",
        "notes": "主泵 B 驱动冷段水返回堆芯",
    },
    # --- 1B. Primary Pressure, Inventory & Surge-Line Coupling (Forward + Feedback, Qi et al. Fig. 2 & Fig. 4) ---
    {
        "interface_id": "IF_009", "source_region": "CORE", "target_region": "RCS_BULK",
        "medium_or_action_type": "inventory_thermal_expansion", "known_direction": "forward_coupling",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4: lumped RCS liquid control volume V1(T1, P)",
        "notes": "堆芯产热/温升改变一回路集总水容积、空泡份额与活度",
    },
    {
        "interface_id": "IF_010", "source_region": "RCS_BULK", "target_region": "CORE",
        "medium_or_action_type": "reactivity_and_cooling_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4: RCS void/inventory feeds back to core cooling & moderator reactivity",
        "notes": "一回路空泡/装量变化反向影响慢化剂反馈与堆芯冷却",
    },
    {
        "interface_id": "IF_011", "source_region": "RCS_BULK", "target_region": "PRZR",
        "medium_or_action_type": "surge_inventory_coupling", "known_direction": "forward_coupling",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4 & Ouyang 2005 MFM Adjuster: V1 inventory -> V2 pressurizer level/pressure",
        "notes": "一回路装量涨落通过波动管直接驱动稳压器液位与压力",
    },
    {
        "interface_id": "IF_012", "source_region": "PRZR", "target_region": "RCS_BULK",
        "medium_or_action_type": "pressure_control_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4: V2 pressurizer pressure sets RCS saturation/void state",
        "notes": "稳压器压力/喷淋/电加热器反向调节一回路压力与空泡",
    },
    {
        "interface_id": "IF_013", "source_region": "CORE", "target_region": "PRZR",
        "medium_or_action_type": "pressure_thermal_coupling", "known_direction": "forward_coupling",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4: core power/Tavg expansion couples directly to lumped pressurizer",
        "notes": "堆芯热功率与平均温度瞬态引起稳压器压力/液位波动",
    },
    {
        "interface_id": "IF_014", "source_region": "PRZR", "target_region": "CORE",
        "medium_or_action_type": "pressure_safety_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4: system pressure P governs core DNBR and scram setpoint",
        "notes": "系统压力直接影响堆芯偏离泡核沸腾比 DNBR 与低压停堆",
    },
    {
        "interface_id": "IF_015", "source_region": "HL_A", "target_region": "PRZR",
        "medium_or_action_type": "surge_line_connection", "known_direction": "forward_coupling",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: pressurizer surge line attaches to Hot Leg A",
        "notes": "稳压器波动管几何连接于 A 环路热段",
    },
    {
        "interface_id": "IF_016", "source_region": "PRZR", "target_region": "HL_A",
        "medium_or_action_type": "subcooling_pressure_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2 & Fig. 4: P/TSAT defines Hot Leg A subcooling margin SCMA",
        "notes": "稳压器饱和温度/压力决定热段 A 过冷度裕量 SCMA",
    },
    {
        "interface_id": "IF_017", "source_region": "PRZR", "target_region": "HL_B",
        "medium_or_action_type": "subcooling_pressure_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4: shared RCS pressure P/TSAT defines Hot Leg B subcooling SCMB",
        "notes": "一回路公共饱和温度/压力决定热段 B 过冷度裕量 SCMB",
    },
    # --- 1C. Secondary Steam & Feedwater Loop (Forward + Back-pressure / Control Feedback) ---
    {
        "interface_id": "IF_018", "source_region": "SG_A", "target_region": "ST_A",
        "medium_or_action_type": "secondary_steam_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: SG-A steam outlet -> Main Steam Line A",
        "notes": "SG-A 产生蒸汽送入主蒸汽管线 A（含安全阀 WRLA）",
    },
    {
        "interface_id": "IF_019", "source_region": "ST_A", "target_region": "SG_A",
        "medium_or_action_type": "steam_demand_pressure_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4: steam discharge WSTA/WRLA governs SG-A pressure PSGA & swell/shrink",
        "notes": "主蒸汽流量/排汽变化反向驱动 SG-A 压力、液位与传热功率",
    },
    {
        "interface_id": "IF_020", "source_region": "SG_B", "target_region": "ST_B",
        "medium_or_action_type": "secondary_steam_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: SG-B steam outlet -> lumped 2x Main Steam Line B",
        "notes": "SG-B 蒸汽送入集总主蒸汽管线 B（含安全阀 WRLB）",
    },
    {
        "interface_id": "IF_021", "source_region": "ST_B", "target_region": "SG_B",
        "medium_or_action_type": "steam_demand_pressure_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 4: steam discharge WSTB/WRLB governs SG-B pressure PSGB & level",
        "notes": "主蒸汽 B 流量/排汽变化反向驱动 SG-B 压力与液位",
    },
    {
        "interface_id": "IF_022", "source_region": "ST_A", "target_region": "TURB_COND",
        "medium_or_action_type": "secondary_steam_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: Main Steam Line A -> Main Steam Header / Turbine / Condenser",
        "notes": "A 侧蒸汽汇入主蒸汽母管并驱动汽轮机",
    },
    {
        "interface_id": "IF_023", "source_region": "TURB_COND", "target_region": "ST_A",
        "medium_or_action_type": "turbine_load_backpressure_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: turbine governor/trip TBLD directly throttles steam flow WSTA & triggers WRLA",
        "notes": "汽轮机甩负荷/跳闸（TBLD）反向节流 A 侧蒸汽并触发排汽阀",
    },
    {
        "interface_id": "IF_024", "source_region": "ST_B", "target_region": "TURB_COND",
        "medium_or_action_type": "secondary_steam_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: Main Steam Line B -> Main Steam Header / Turbine / Condenser",
        "notes": "B 侧蒸汽汇入主蒸汽母管并驱动汽轮机",
    },
    {
        "interface_id": "IF_025", "source_region": "TURB_COND", "target_region": "ST_B",
        "medium_or_action_type": "turbine_load_backpressure_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: turbine governor/trip TBLD directly throttles steam flow WSTB & triggers WRLB",
        "notes": "汽轮机甩负荷/跳闸（TBLD）反向节流 B 侧蒸汽并触发排汽阀",
    },
    {
        "interface_id": "IF_026", "source_region": "TURB_COND", "target_region": "FW_A",
        "medium_or_action_type": "secondary_feedwater_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: Condenser / Feedwater Pump -> Feedwater Line A",
        "notes": "凝汽器经给水泵送往 A 侧给水管线",
    },
    {
        "interface_id": "IF_027", "source_region": "TURB_COND", "target_region": "FW_B",
        "medium_or_action_type": "secondary_feedwater_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: Condenser / Feedwater Pump -> lumped 2x Feedwater Line B",
        "notes": "凝汽器经给水泵送往 B 侧集总给水管线",
    },
    {
        "interface_id": "IF_028", "source_region": "FW_A", "target_region": "SG_A",
        "medium_or_action_type": "secondary_feedwater_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2 & Fig. 4: Feedwater A -> SG-A secondary side",
        "notes": "给水 A 补入 SG-A 维持液位与换热",
    },
    {
        "interface_id": "IF_029", "source_region": "SG_A", "target_region": "FW_A",
        "medium_or_action_type": "level_control_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "PWR 3-element SG level controller (Qi et al. Fig. 2): NSGA/LSGA regulates WFWA",
        "notes": "SG-A 水位三冲量控制系统反向调节给水流量 WFWA",
    },
    {
        "interface_id": "IF_030", "source_region": "FW_B", "target_region": "SG_B",
        "medium_or_action_type": "secondary_feedwater_flow", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2 & Fig. 4: Feedwater B -> SG-B secondary side",
        "notes": "给水 B 补入 SG-B 维持液位与换热",
    },
    {
        "interface_id": "IF_031", "source_region": "SG_B", "target_region": "FW_B",
        "medium_or_action_type": "level_control_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "PWR 3-element SG level controller (Qi et al. Fig. 2): NSGB/LSGB regulates WFWB",
        "notes": "SG-B 水位三冲量控制系统反向调节给水流量 WFWB",
    },
    # --- 1D. CVCS & ECCS/RHR Auxiliary & Safety Injection Interfaces (Forward + Control Feedback) ---
    {
        "interface_id": "IF_032", "source_region": "CVCS", "target_region": "RCS_BULK",
        "medium_or_action_type": "cvcs_inventory_control", "known_direction": "forward_flow",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: CVCS charging/letdown WCHG/WLD <-> RCS inventory",
        "notes": "化容系统上充/下泄维持一回路水装量",
    },
    {
        "interface_id": "IF_033", "source_region": "PRZR", "target_region": "CVCS",
        "medium_or_action_type": "charging_control_feedback", "known_direction": "feedback",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "PWR CVCS control logic (Ouyang 2005 MFM Actor): LVPZ drives charging flow WCHG",
        "notes": "稳压器液位偏差驱动化容上充流量 WCHG 补偿",
    },
    {
        "interface_id": "IF_034", "source_region": "CVCS", "target_region": "CORE",
        "medium_or_action_type": "boron_reactivity_control", "known_direction": "forward_coupling",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: soluble boron PPM -> core boron reactivity RHBR",
        "notes": "硼浓度 PPM 直接调节堆芯硼反应性 RHBR",
    },
    {
        "interface_id": "IF_035", "source_region": "ECCS_RHR", "target_region": "RCS_BULK",
        "medium_or_action_type": "safety_injection_flow", "known_direction": "forward_flow",
        "activation_condition": "si_or_low_pressure", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: HPI/Accumulator/LPSI (WHPI, WCFT, WLPI, WECS) inject into RCS",
        "notes": "高/低压安注与蓄压箱向一回路补水",
    },
    {
        "interface_id": "IF_036", "source_region": "PRZR", "target_region": "ECCS_RHR",
        "medium_or_action_type": "si_actuation_interlock", "known_direction": "feedback",
        "activation_condition": "low_pressure_interlock", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "PWR ESFAS safety injection interlock: low RCS pressure P actuates HPI/WCFT/WLPI",
        "notes": "一回路低压力触发安全注入联锁（WHPI/WECS/WCFT/WLPI）",
    },
    {
        "interface_id": "IF_037", "source_region": "ECCS_RHR", "target_region": "CORE",
        "medium_or_action_type": "core_reflood_and_rhr", "known_direction": "forward_flow",
        "activation_condition": "si_or_rhr_cooling", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: ECCS/RHR refloods core LVCR and removes decay heat QRHR",
        "notes": "安注/余热排出系统用于堆芯再淹没与停堆余热排出",
    },
    # --- 1E. Normal Design Relief & Environmental Radiation Monitoring Interfaces ---
    {
        "interface_id": "IF_038", "source_region": "PRZR", "target_region": "CONT",
        "medium_or_action_type": "porv_relief_discharge", "known_direction": "forward_flow",
        "activation_condition": "porv_or_safety_valve_open", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Fig. 2: Pressurizer PORV/safety valves (WUP) discharge to containment relief tank",
        "notes": "稳压器卸压阀/安全阀设计排放通道进入安全壳",
    },
    {
        "interface_id": "IF_039", "source_region": "CONT", "target_region": "RAD_ENV",
        "medium_or_action_type": "radiation_monitoring_and_release", "known_direction": "forward_monitoring",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Table 2 & CCPG Table A1: containment air monitored by RM1 and offsite release STRB",
        "notes": "安全壳厂房空气辐射监测 RM1 与安全壳外排率 STRB（正常设计监测接口）",
    },
    {
        "interface_id": "IF_040", "source_region": "ST_A", "target_region": "RAD_ENV",
        "medium_or_action_type": "radiation_monitoring_and_release", "known_direction": "forward_monitoring",
        "activation_condition": "steam_line_monitor_or_msv_open", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Table 2: main steam line monitor RM2 and SG relief valve release STSG",
        "notes": "主蒸汽管线 A 辐射监测 RM2 及安全阀外排 STSG（正常设计监测接口）",
    },
    {
        "interface_id": "IF_041", "source_region": "ST_B", "target_region": "RAD_ENV",
        "medium_or_action_type": "radiation_monitoring_and_release", "known_direction": "forward_monitoring",
        "activation_condition": "steam_line_monitor_or_msv_open", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Table 2: main steam line monitor RM2 and SG relief valve release STSG",
        "notes": "主蒸汽管线 B 辐射监测 RM2 及安全阀外排 STSG（正常设计监测接口）",
    },
    {
        "interface_id": "IF_042", "source_region": "TURB_COND", "target_region": "RAD_ENV",
        "medium_or_action_type": "radiation_monitoring_and_release", "known_direction": "forward_monitoring",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Table 2: condenser air ejector off-gas monitor RM3 & release STTB",
        "notes": "凝汽器抽气器排气辐射监测 RM3 与外排率 STTB（共享下游监测接口）",
    },
    {
        "interface_id": "IF_043", "source_region": "CVCS", "target_region": "RAD_ENV",
        "medium_or_action_type": "aux_building_rad_monitoring", "known_direction": "forward_monitoring",
        "activation_condition": "always_normal", "applicability_scope": "normal_and_accident",
        "interface_tier": "confirmed_normal_interface",
        "evidence_source": "Qi et al. 2022 Table 2: auxiliary building air monitor RM4 monitors CVCS room air",
        "notes": "辅助厂房空气辐射监测 RM4 监测化容系统所在厂房区域（正常设计监测接口）",
    },
    # --- 2. Accident-Condition Mechanism Hypotheses (NOT silently baked into normal skeleton!) ---
    {
        "interface_id": "IF_H01", "source_region": "RCS_BULK", "target_region": "CONT",
        "medium_or_action_type": "accident_break_discharge", "known_direction": "forward_hypothesis",
        "activation_condition": "loca_break_in_containment", "applicability_scope": "accident_hypothesis_only",
        "interface_tier": "accident_hypothesis",
        "evidence_source": "PCTRAN Malfunction #1/#2 (LOCA/LOCAC) & build_full_plant_graph.py:L265",
        "notes": "事故机理假设：一回路压力边界破口向安全壳喷放质量与能量（待数据验证）",
    },
    {
        "interface_id": "IF_H02", "source_region": "RCS_BULK", "target_region": "RAD_ENV",
        "medium_or_action_type": "accident_activity_release", "known_direction": "forward_hypothesis",
        "activation_condition": "loca_airborne_activity", "applicability_scope": "accident_hypothesis_only",
        "interface_tier": "accident_hypothesis",
        "evidence_source": "Stage 3 zero-leak bridge hypothesis (VOL -> RM1): RCS activity reaches containment air monitor RM1",
        "notes": "事故机理假设：一回路破口将冷却剂活度直接带入安全壳监测器 RM1（待数据验证）",
    },
    {
        "interface_id": "IF_H03", "source_region": "SG_A", "target_region": "RAD_ENV",
        "medium_or_action_type": "accident_sgtr_activity_transfer", "known_direction": "forward_hypothesis",
        "activation_condition": "sgatr_tube_rupture", "applicability_scope": "accident_hypothesis_only",
        "interface_tier": "accident_hypothesis",
        "evidence_source": "CCPG Table A4 & Stage 3 hypothesis (NSGA/LSGA -> RM2/RM3): SG-A tube rupture bypasses to secondary rad monitors",
        "notes": "事故机理假设：SG-A 传热管破口使一回路活度跨边界进入二次侧共享辐射监测 RM2/RM3（待数据验证）",
    },
    {
        "interface_id": "IF_H04", "source_region": "SG_B", "target_region": "RAD_ENV",
        "medium_or_action_type": "accident_sgtr_activity_transfer", "known_direction": "forward_hypothesis",
        "activation_condition": "sgbtr_tube_rupture", "applicability_scope": "accident_hypothesis_only",
        "interface_tier": "accident_hypothesis",
        "evidence_source": "CCPG Table A4 & Stage 3 hypothesis (NSGB/LSGB -> RM2/RM3): SG-B tube rupture bypasses to secondary rad monitors",
        "notes": "事故机理假设：SG-B 传热管破口使一回路活度跨边界进入二次侧共享辐射监测 RM2/RM3（待数据验证）",
    },
    {
        "interface_id": "IF_H05", "source_region": "ST_A", "target_region": "CONT",
        "medium_or_action_type": "accident_steam_break_discharge", "known_direction": "forward_hypothesis",
        "activation_condition": "slbic_break_in_containment", "applicability_scope": "accident_hypothesis_only",
        "interface_tier": "accident_hypothesis",
        "evidence_source": "PCTRAN Malfunction #3 (SLBIC) & build_full_plant_graph.py:L268",
        "notes": "事故机理假设：安全壳内主蒸汽管线 A 破口向安全壳喷放蒸汽（待数据验证）",
    },
    {
        "interface_id": "IF_H06", "source_region": "FW_B", "target_region": "CONT",
        "medium_or_action_type": "accident_feedwater_break_discharge", "known_direction": "forward_hypothesis",
        "activation_condition": "flb_break_in_containment", "applicability_scope": "accident_hypothesis_only",
        "interface_tier": "accident_hypothesis",
        "evidence_source": "PCTRAN Malfunction #14 (FLB) & build_full_plant_graph.py:L269",
        "notes": "事故机理假设：给水管线破口向安全壳泄放（仅 FLB 专项适用，待数据验证）",
    },
    # --- 3. Severe-Accident Stage Interface (Explicitly bounded to severe accident regime) ---
    {
        "interface_id": "IF_S01", "source_region": "CORE", "target_region": "CONT",
        "medium_or_action_type": "severe_accident_corium_and_h2", "known_direction": "forward_severe_only",
        "activation_condition": "core_uncovery_and_melt", "applicability_scope": "severe_accident_only",
        "interface_tier": "severe_accident_interface",
        "evidence_source": "Qi et al. 2022 Table 2 (FRCL/FRZR/TSLP -> MH2/CNH2/TDBR/MDBR/MCRT/MGAS) & build_full_plant_graph.py:L267",
        "notes": "严重事故后期通道：包壳锆水反应产氢与熔融物落入安全壳腔室（不适用于设计基准早期阶段）",
    },
]
