"""Stage 1 frozen configuration, variable audit metadata, and physical graph spec.

All physical topology definitions and loop scaling factors are grounded in the
upstream PCTRAN PWR 3-Loop simulator mimic and thermal-hydraulic model published
in Qi et al. (2022), Scientific Data 9:766 (Figs. 2 and 4), and cross-checked
against the 97 operational CSV columns at pinned commit a8d54ed.
"""

from __future__ import annotations

from pathlib import Path

UPSTREAM_REPO = "https://github.com/thu-inet/NuclearPowerPlantAccidentData"
UPSTREAM_COMMIT = "a8d54ed0ed2c037bd39938d51f46c8f0df94b002"
PROTOCOL_VERSION = "stage1-v1.0"
GRAPH_SPEC_VERSION = "pctran-3loop-fig2-v1.0"
SPLIT_VERSION = "sev-group-split-v1.0"

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_NPPAD_DIR = ROOT_DIR / "data" / "raw" / "NPPAD"
PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "stage1"
OUTPUTS_DIR = ROOT_DIR / "outputs" / "stage1"

# Time-alignment protocol proven via Accident run script.Q (Delay=100s, Ramp=10s)
# and verified across all 210 SGATR/SGBTR trajectories + SGBTR/110 scram timing.
SAMPLING_DT_S = 10.0
REPORT_COMMAND_TIME_S = 0.5
INJECTION_DELAY_S = 100.0
INJECTION_RAMP_S = 10.0
ANCHOR_TIME_S = 110.0  # First native CSV sample strictly after fault initiation
MAIN_WINDOW_POINTS = 6   # 110, 120, 130, 140, 150, 160 s
EARLY_WINDOW_POINTS = 3  # 110, 120, 130 s

RANDOM_SEED = 20261204
BOOTSTRAP_ITERS = 10000

# Strictly forbidden fields (direct fault-side leakage or metadata/label sources)
FORBIDDEN_DIRECT_LEAK = frozenset({"WTRA", "WTRB"})
FORBIDDEN_META_FIELDS = frozenset(
    {
        "TIME",
        "accident_dir",
        "filename",
        "severity",
        "malfunction_id",
        "true_side",
        "injection_status",
    }
)

# Primary Q1 core whitelist (docs/stage1/README.md Section 2)
WHITELIST_CORE_PAIRS: tuple[tuple[str, str, str, float, float], ...] = (
    # (col_A, col_B, physical_quantity, scale_A, scale_B)
    ("PSGA", "PSGB", "sg_pressure_bar", 1.0, 1.0),
    ("LSGA", "LSGB", "sg_wide_level_m", 1.0, 1.0),
)

# Extended verified A/B thermal-hydraulic whitelist (all 9 active paired channels
# in SGATR/SGBTR; extensive flows/powers carry PCTRAN Fig.2 1xSG vs 2xSG scaling)
WHITELIST_EXTENDED_PAIRS: tuple[tuple[str, str, str, float, float], ...] = (
    ("PSGA", "PSGB", "sg_pressure_bar", 1.0, 1.0),
    ("LSGA", "LSGB", "sg_wide_level_m", 1.0, 1.0),
    ("NSGA", "NSGB", "sg_narrow_level_pct", 1.0, 1.0),
    ("QMGA", "QMGB", "sg_heat_removal_mw", 1.0, 2.0),
    ("WFWA", "WFWB", "sg_feedwater_flow_thr", 1.0, 2.0),
    ("WSTA", "WSTB", "sg_steam_flow_thr", 1.0, 2.0),
    ("THA", "THB", "hot_leg_temp_c", 1.0, 1.0),
    ("TCA", "TCB", "cold_leg_temp_c", 1.0, 1.0),
    ("SCMA", "SCMB", "loop_subcooling_c", 1.0, 1.0),
)

# Shared plant-level active ordinary channels (mapped to CORE and PRZR nodes)
SHARED_CONTEXT_CHANNELS: dict[str, tuple[str, str, float]] = {
    # channel: (node, slot, loop_scale)
    "P": ("PRZR", "pressure", 1.0),
    "LVPZ": ("PRZR", "wide_level", 1.0),
    "TSAT": ("PRZR", "temperature", 1.0),
    "TAVG": ("CORE", "temperature", 1.0),
    "QMWT": ("CORE", "thermal_power", 3.0),  # 3-loop total thermal power -> per-loop equiv
    "PWR": ("CORE", "power_pct", 1.0),
}

# Physical quantity slots for the 12-node typed regional graph (shared across all nodes)
GRAPH_SLOTS: tuple[str, ...] = (
    "pressure",
    "wide_level",
    "narrow_level",
    "mass_flow",
    "temperature",
    "subcooling",
    "thermal_power",
)

# 12 Physical Region Nodes grounded in PCTRAN PWR 3-Loop Fig. 2 & Fig. 4
GRAPH_NODES: tuple[str, ...] = (
    "SG_A",
    "SG_B",
    "HL_A",
    "HL_B",
    "CL_A",
    "CL_B",
    "FW_A",
    "FW_B",
    "ST_A",
    "ST_B",
    "CORE",
    "PRZR",
)

# Channel -> (node_name, physical_slot, scale_divisor)
# Scale divisor normalizes extensive 1xSG vs 2xSG vs 3-loop quantities using fixed
# plant geometry from PCTRAN Fig. 2 (no test-set statistics involved).
NODE_CHANNEL_MAP: dict[str, tuple[str, str, float]] = {
    # SG-A & SG-B (candidate localization nodes)
    "PSGA": ("SG_A", "pressure", 1.0),
    "LSGA": ("SG_A", "wide_level", 1.0),
    "NSGA": ("SG_A", "narrow_level", 1.0),
    "QMGA": ("SG_A", "thermal_power", 1.0),
    "PSGB": ("SG_B", "pressure", 1.0),
    "LSGB": ("SG_B", "wide_level", 1.0),
    "NSGB": ("SG_B", "narrow_level", 1.0),
    "QMGB": ("SG_B", "thermal_power", 2.0),
    # Primary Hot Legs
    "THA": ("HL_A", "temperature", 1.0),
    "SCMA": ("HL_A", "subcooling", 1.0),
    "THB": ("HL_B", "temperature", 1.0),
    "SCMB": ("HL_B", "subcooling", 1.0),
    # Primary Cold Legs
    "TCA": ("CL_A", "temperature", 1.0),
    "TCB": ("CL_B", "temperature", 1.0),
    # Secondary Feedwater Branches
    "WFWA": ("FW_A", "mass_flow", 1.0),
    "WFWB": ("FW_B", "mass_flow", 2.0),
    # Secondary Steam Branches
    "WSTA": ("ST_A", "mass_flow", 1.0),
    "WSTB": ("ST_B", "mass_flow", 2.0),
    # Shared Core & Pressurizer
    "TAVG": ("CORE", "temperature", 1.0),
    "QMWT": ("CORE", "thermal_power", 3.0),
    "P": ("PRZR", "pressure", 1.0),
    "LVPZ": ("PRZR", "wide_level", 1.0),
    "TSAT": ("PRZR", "temperature", 1.0),
}

# Undirected physical edges reflecting primary/secondary mass & heat transfer paths
# in PCTRAN Fig. 2 & Fig. 4. PRZR connects symmetrically to CORE (matching Fig. 4
# lumped RCS control volume V1 <-> V2) to avoid artificial A-side topology bias.
PHYSICAL_EDGES: tuple[tuple[str, str, str], ...] = (
    ("CORE", "HL_A", "primary_hot_leg_A"),
    ("HL_A", "SG_A", "primary_to_sg_A_heat_transfer"),
    ("SG_A", "CL_A", "sg_A_to_cold_leg_A"),
    ("CL_A", "CORE", "cold_leg_A_return"),
    ("FW_A", "SG_A", "feedwater_A_to_sg_A"),
    ("SG_A", "ST_A", "sg_A_to_steam_line_A"),
    ("CORE", "HL_B", "primary_hot_leg_B"),
    ("HL_B", "SG_B", "primary_to_sg_B_heat_transfer"),
    ("SG_B", "CL_B", "sg_B_to_cold_leg_B"),
    ("CL_B", "CORE", "cold_leg_B_return"),
    ("FW_B", "SG_B", "feedwater_B_to_sg_B"),
    ("SG_B", "ST_B", "sg_B_to_steam_line_B"),
    ("CORE", "PRZR", "rcs_lumped_volume_to_pressurizer"),
)

# Complete 97-variable metadata registry (from NPPAD Table 2 + PCTRAN Fig. 2)
VARIABLE_META: dict[str, tuple[str, str, str]] = {
    # col: (region, unit, description)
    "TIME": ("META", "sec", "Simulation clock time"),
    "P": ("PRZR", "bar", "RCS / Pressurizer pressure"),
    "TAVG": ("CORE", "C", "RCS average temperature"),
    "THA": ("HL_A", "C", "Hot leg A temperature"),
    "THB": ("HL_B", "C", "Hot leg B temperature"),
    "TCA": ("CL_A", "C", "Cold leg A temperature"),
    "TCB": ("CL_B", "C", "Cold leg B temperature"),
    "WRCA": ("CL_A", "t/hr", "Reactor coolant loop A flow (1x)"),
    "WRCB": ("CL_B", "t/hr", "Reactor coolant loop B flow (2x lumped)"),
    "PSGA": ("SG_A", "bar", "Steam generator A pressure"),
    "PSGB": ("SG_B", "bar", "Steam generator B pressure"),
    "WFWA": ("FW_A", "t/hr", "SG A feedwater flow (1x)"),
    "WFWB": ("FW_B", "t/hr", "SG B feedwater flow (2x lumped)"),
    "WSTA": ("ST_A", "t/hr", "SG A steam flow (1x)"),
    "WSTB": ("ST_B", "t/hr", "SG B steam flow (2x lumped)"),
    "VOL": ("RCS", "m3", "RCS liquid volume"),
    "LVPZ": ("PRZR", "%", "Pressurizer level"),
    "VOID": ("RCS", "%", "RCS void fraction"),
    "WLR": ("RCS", "t/hr", "RCS break leak flow"),
    "WUP": ("PRZR", "t/hr", "Pressurizer PORV and safety valve flow"),
    "HUP": ("PRZR", "kJ/kg", "Pressurizer discharge specific enthalpy"),
    "HLW": ("RCS", "kJ/kg", "RCS leak specific enthalpy"),
    "WHPI": ("ECCS", "t/hr", "High-pressure injection flow"),
    "WECS": ("ECCS", "t/hr", "Total ECCS / CVCS injection flow"),
    "QMWT": ("CORE", "MW", "Total core thermal power"),
    "LSGA": ("SG_A", "m", "SG A wide-range level"),
    "LSGB": ("SG_B", "m", "SG B wide-range level"),
    "QMGA": ("SG_A", "MW", "SG A heat removal power (1x)"),
    "QMGB": ("SG_B", "MW", "SG B heat removal power (2x lumped)"),
    "NSGA": ("SG_A", "%", "SG A narrow-range level"),
    "NSGB": ("SG_B", "%", "SG B narrow-range level"),
    "TBLD": ("TURBINE", "%", "Turbine load"),
    "WTRA": ("SG_A", "t/hr", "SG A tube rupture leak flow [FORBIDDEN]"),
    "WTRB": ("SG_B", "t/hr", "SG B tube rupture leak flow [FORBIDDEN]"),
    "TSAT": ("PRZR", "C", "Pressurizer saturation temperature"),
    "QRHR": ("RHR", "MW", "RHR heat removal rate"),
    "LVCR": ("CORE", "m", "Core water level"),
    "SCMA": ("HL_A", "C", "Loop A subcooling margin"),
    "SCMB": ("HL_B", "C", "Loop B subcooling margin"),
    "FRCL": ("CORE", "%", "Cladding failure fraction"),
    "PRB": ("CONT", "bar", "Containment pressure"),
    "PRBA": ("CONT", "bar", "Containment partial air pressure"),
    "TRB": ("CONT", "C", "Containment temperature"),
    "LWRB": ("CONT", "m", "Containment sump water level"),
    "DNBR": ("CORE", "-", "Departure from nucleate boiling ratio"),
    "QFCL": ("CONT", "MW", "Containment fan cooler heat removal"),
    "WBK": ("CONT", "t/hr", "Total break flow entering containment"),
    "WSPY": ("PRZR", "t/hr", "Pressurizer spray flow"),
    "WCSP": ("CONT", "t/hr", "Containment spray flow"),
    "HTR": ("PRZR", "kW", "Pressurizer heater power"),
    "MH2": ("CONT", "kg", "Hydrogen mass generated"),
    "CNH2": ("CONT", "%", "Containment hydrogen concentration"),
    "RHBR": ("CORE", "%dk/k", "Soluble boron reactivity"),
    "RHMT": ("CORE", "%dk/k", "Moderator temperature reactivity"),
    "RHFL": ("CORE", "%dk/k", "Fuel Doppler reactivity"),
    "RHRD": ("CORE", "%dk/k", "Control rod reactivity"),
    "RH": ("CORE", "%dk/k", "Total reactivity"),
    "PWNT": ("CORE", "%", "Nuclear flux power"),
    "PWR": ("CORE", "%", "Core thermal power (%)"),
    "TFSB": ("CORE", "C", "Submerged fuel average temperature"),
    "TFPK": ("CORE", "C", "Peak fuel temperature"),
    "TF": ("CORE", "C", "Average fuel temperature"),
    "TPCT": ("CORE", "C", "Peak cladding temperature"),
    "WCFT": ("ECCS", "t/hr", "Accumulator flow"),
    "WLPI": ("ECCS", "t/hr", "LPSI / RHR flow"),
    "WCHG": ("CVCS", "t/hr", "Charging flow"),
    "RM1": ("RAD", "CPM", "Containment air radiation monitor"),
    "RM2": ("RAD", "CPM", "Shared steam line radiation monitor"),
    "RM3": ("RAD", "CPM", "Condenser off-gas radiation monitor"),
    "RM4": ("RAD", "CPM", "Auxiliary building air radiation monitor"),
    "RC87": ("RAD", "CPM", "Primary coolant activity"),
    "RC131": ("RAD", "GBq/cc", "Primary coolant I-131 equivalent"),
    "STRB": ("RAD", "GBq/s", "Containment radiation release rate"),
    "STSG": ("RAD", "GBq/s", "SG valves radiation release rate"),
    "STTB": ("RAD", "GBq/s", "Condenser off-gas radiation release rate"),
    "RBLK": ("CONT", "kg", "Total leakage out of containment"),
    "SGLK": ("SG_SHARED", "kg", "Total leakage out of SGs"),
    "DTHY": ("RAD", "mSv/hr", "EAB thyroid dose rate"),
    "DWB": ("RAD", "mSv/hr", "EAB whole-body dose rate"),
    "WRLA": ("ST_A", "t/hr", "SG A MSV/ADV relief flow"),
    "WRLB": ("ST_B", "t/hr", "SG B MSV/ADV relief flow"),
    "WLD": ("CVCS", "t/hr", "Letdown flow"),
    "MBK": ("CONT", "kg", "Integrated break flow"),
    "EBK": ("CONT", "MJ", "Integrated break energy"),
    "TKLV": ("ECCS", "m3", "RWST water volume"),
    "FRZR": ("CORE", "%", "Zr oxidation fraction"),
    "TDBR": ("CONT", "C", "Cavity debris temperature"),
    "MDBR": ("CONT", "kg", "Corium mass in drywell"),
    "MCRT": ("CONT", "kg", "Molten concrete mass"),
    "MGAS": ("CONT", "kg", "CCI gas mass"),
    "TCRT": ("CONT", "C", "Molten concrete temperature"),
    "TSLP": ("CORE", "C", "Lower plenum debris temperature"),
    "PPM": ("CVCS", "ppm", "RCS boron concentration"),
    "RRCA": ("CL_A", "-", "Loop A flow ratio"),
    "RRCB": ("CL_B", "-", "Loop B flow ratio"),
    "RRCO": ("CORE", "-", "Core flow ratio"),
    "WFLB": ("FW_SHARED", "kg/s", "Feedwater line break flow"),
}
