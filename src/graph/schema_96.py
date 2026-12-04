"""Shared 96-variable schema, physical slot mapping, A/B symmetry pairs, and
PCTRAN mechanism edge definitions.

Grounds all 96 non-TIME operational variables from NPPAD (Qi et al., 2022,
Scientific Data 9:766) into:
  - 18 physical region nodes (aligned 1-to-1 with data/processed/full_plant_graph_v1.json)
  - 96 operational variable nodes (aligned 1-to-1 with src/stage1/config.py VARIABLE_META
    and data/processed/stage1/variable_audit.csv)
  - 13 symmetrical A/B variable pairs (1x SG-A vs 2x lumped SG-B)
  - Intra-region equation/mechanism edges & cross-region physical transport projections

Zero third-party dependencies (pure Python 3.12 stdlib).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
STAGE1_DIR = ROOT_DIR / "src" / "stage1"
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from config import (  # noqa: E402
    FORBIDDEN_DIRECT_LEAK,
    GRAPH_NODES as STAGE1_GRAPH_NODES,
    NODE_CHANNEL_MAP as STAGE1_NODE_CHANNEL_MAP,
    VARIABLE_META,
)
from build_full_plant_graph import (  # noqa: E402
    DIRECT_LEAK_VARS,
    EDGES as REGION_EDGES,
    NODES as REGION_NODES,
    VAR_TO_NODE,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
STAGE1_PROCESSED_DIR = PROCESSED_DIR / "stage1"
OUTPUT_GRAPH96_DIR = ROOT_DIR / "outputs" / "graph_96"

# Semantic slot taxonomy covering all 96 variables (extending Stage 1's 7 slots)
VAR_SLOT: dict[str, str] = {
    # CORE (19)
    "TAVG": "temperature",
    "QMWT": "thermal_power",
    "LVCR": "wide_level",
    "FRCL": "damage_fraction",
    "DNBR": "safety_margin",
    "RHBR": "reactivity",
    "RHMT": "reactivity",
    "RHFL": "reactivity",
    "RHRD": "reactivity",
    "RH": "reactivity",
    "PWNT": "power_pct",
    "PWR": "power_pct",
    "TFSB": "temperature",
    "TFPK": "temperature",
    "TF": "temperature",
    "TPCT": "temperature",
    "FRZR": "damage_fraction",
    "TSLP": "temperature",
    "RRCO": "flow_ratio",
    # PRZR (7)
    "P": "pressure",
    "LVPZ": "wide_level",
    "WUP": "mass_flow",
    "HUP": "enthalpy",
    "TSAT": "temperature",
    "WSPY": "mass_flow",
    "HTR": "thermal_power",
    # HL_A / HL_B (4)
    "THA": "temperature",
    "SCMA": "subcooling",
    "THB": "temperature",
    "SCMB": "subcooling",
    # CL_A / CL_B (6)
    "TCA": "temperature",
    "WRCA": "mass_flow",
    "RRCA": "flow_ratio",
    "TCB": "temperature",
    "WRCB": "mass_flow",
    "RRCB": "flow_ratio",
    # RCS_BULK (6)
    "VOL": "volume",
    "VOID": "void_fraction",
    "WLR": "leak_flow",
    "HLW": "enthalpy",
    "RC87": "activity",
    "RC131": "activity",
    # SG_A / SG_B (10)
    "PSGA": "pressure",
    "LSGA": "wide_level",
    "QMGA": "thermal_power",
    "NSGA": "narrow_level",
    "WTRA": "leak_flow",
    "PSGB": "pressure",
    "LSGB": "wide_level",
    "QMGB": "thermal_power",
    "NSGB": "narrow_level",
    "WTRB": "leak_flow",
    # ST_A / ST_B (4)
    "WSTA": "mass_flow",
    "WRLA": "mass_flow",
    "WSTB": "mass_flow",
    "WRLB": "mass_flow",
    # FW_A / FW_B (3)
    "WFWA": "mass_flow",
    "WFWB": "mass_flow",
    "WFLB": "leak_flow",
    # TURB_COND (4)
    "TBLD": "power_pct",
    "SGLK": "leak_mass",
    "RM2": "radiation",
    "RM3": "radiation",
    # CVCS (3)
    "WCHG": "mass_flow",
    "WLD": "mass_flow",
    "PPM": "concentration",
    # ECCS_RHR (6)
    "WHPI": "mass_flow",
    "WECS": "mass_flow",
    "QRHR": "thermal_power",
    "WCFT": "mass_flow",
    "WLPI": "mass_flow",
    "TKLV": "volume",
    # CONT (18)
    "PRB": "pressure",
    "PRBA": "pressure",
    "TRB": "temperature",
    "LWRB": "wide_level",
    "QFCL": "thermal_power",
    "WBK": "leak_flow",
    "WCSP": "mass_flow",
    "MH2": "gas_mass",
    "CNH2": "concentration",
    "RM1": "radiation",
    "RBLK": "leak_mass",
    "MBK": "leak_mass",
    "EBK": "leak_energy",
    "TDBR": "temperature",
    "MDBR": "corium_mass",
    "MCRT": "corium_mass",
    "MGAS": "gas_mass",
    "TCRT": "temperature",
    # RAD_ENV (6)
    "RM4": "radiation",
    "STRB": "release_rate",
    "STSG": "release_rate",
    "STTB": "release_rate",
    "DTHY": "dose_rate",
    "DWB": "dose_rate",
}

# All 13 A/B paired variables across 1x (side A) vs 2x lumped (side B)
# Tuple: (var_A, var_B, node_A, node_B, slot, scale_A, scale_B, symmetry_kind)
SYMMETRIC_AB_PAIRS: tuple[tuple[str, str, str, str, str, float, float, str], ...] = (
    ("THA", "THB", "HL_A", "HL_B", "temperature", 1.0, 1.0, "intensive"),
    ("SCMA", "SCMB", "HL_A", "HL_B", "subcooling", 1.0, 1.0, "intensive"),
    ("TCA", "TCB", "CL_A", "CL_B", "temperature", 1.0, 1.0, "intensive"),
    ("WRCA", "WRCB", "CL_A", "CL_B", "mass_flow", 1.0, 2.0, "extensive_1x_2x"),
    ("RRCA", "RRCB", "CL_A", "CL_B", "flow_ratio", 1.0, 1.0, "normalized_ratio"),
    ("PSGA", "PSGB", "SG_A", "SG_B", "pressure", 1.0, 1.0, "intensive"),
    ("LSGA", "LSGB", "SG_A", "SG_B", "wide_level", 1.0, 1.0, "intensive"),
    ("NSGA", "NSGB", "SG_A", "SG_B", "narrow_level", 1.0, 1.0, "intensive"),
    ("QMGA", "QMGB", "SG_A", "SG_B", "thermal_power", 1.0, 2.0, "extensive_1x_2x"),
    ("WTRA", "WTRB", "SG_A", "SG_B", "leak_flow", 1.0, 1.0, "direct_leak_forbidden"),
    ("WSTA", "WSTB", "ST_A", "ST_B", "mass_flow", 1.0, 2.0, "extensive_1x_2x"),
    ("WRLA", "WRLB", "ST_A", "ST_B", "mass_flow", 1.0, 1.0, "relief_valve_flow"),
    ("WFWA", "WFWB", "FW_A", "FW_B", "mass_flow", 1.0, 2.0, "extensive_1x_2x"),
)

# Directed intra-region equation & mechanism edges: (source, target, mechanism_type, description)
INTRA_REGION_EDGES: tuple[tuple[str, str, str, str], ...] = (
    # CORE: Reactivity balance -> Kinetics -> Thermal power -> Fuel/Clad/Coolant -> Feedback & Damage
    ("RHBR", "RH", "equation_sum", "Soluble boron reactivity component into total reactivity"),
    ("RHMT", "RH", "equation_sum", "Moderator temperature reactivity component into total reactivity"),
    ("RHFL", "RH", "equation_sum", "Fuel Doppler reactivity component into total reactivity"),
    ("RHRD", "RH", "equation_sum", "Control rod reactivity component into total reactivity"),
    ("RH", "PWNT", "kinetics", "Total reactivity drives nuclear flux power"),
    ("PWNT", "PWR", "thermal_lag", "Nuclear flux power drives relative core thermal power"),
    ("PWR", "QMWT", "scaling", "Core thermal power % scales total MW thermal"),
    ("QMWT", "TF", "heat_generation", "Core thermal power heats average fuel temperature"),
    ("TF", "TFPK", "spatial_peaking", "Average fuel temp scales peak fuel temperature"),
    ("TF", "TFSB", "submerged_fuel", "Average fuel temp couples with submerged fuel temp"),
    ("TF", "TPCT", "conduction", "Fuel heat conducts to peak cladding temperature"),
    ("TPCT", "TAVG", "convection", "Cladding heat transfers to RCS average coolant temp"),
    ("QMWT", "TAVG", "energy_balance", "Core thermal power drives RCS average temperature"),
    ("TAVG", "RHMT", "reactivity_feedback", "Moderator temperature feedback to RHMT"),
    ("TF", "RHFL", "reactivity_feedback", "Fuel Doppler temperature feedback to RHFL"),
    ("RRCO", "DNBR", "thermal_margin", "Core flow ratio supports DNB departure ratio"),
    ("QMWT", "DNBR", "thermal_margin", "Core thermal power reduces DNB margin"),
    ("TAVG", "DNBR", "thermal_margin", "Coolant temperature reduces DNB margin"),
    ("LVCR", "TFSB", "uncovery_cooling", "Core water level governs submerged fuel fraction/temp"),
    ("LVCR", "TPCT", "uncovery_cooling", "Core uncovery causes peak cladding heatup"),
    ("TPCT", "FRCL", "damage_threshold", "High cladding temp causes cladding failure"),
    ("TPCT", "FRZR", "chemical_reaction", "High cladding temp drives Zr-H2O oxidation"),
    ("FRCL", "TSLP", "core_relocation", "Fuel/clad failure precedes lower plenum debris heatup"),
    ("LVCR", "TSLP", "core_relocation", "Low core level promotes lower plenum debris heating"),
    # PRZR: Pressure-saturation equilibrium & pressure/level control loops
    ("P", "TSAT", "thermodynamic_sat", "RCS pressure sets pressurizer saturation temperature"),
    ("P", "HTR", "control_loop", "Low RCS pressure activates pressurizer heaters"),
    ("HTR", "P", "thermal_pressurize", "Heater power boils water to raise RCS pressure"),
    ("P", "WSPY", "control_loop", "High RCS pressure activates pressurizer spray"),
    ("WSPY", "P", "condensation_depressurize", "Spray condenses steam to lower RCS pressure"),
    ("P", "WUP", "relief_setpoint", "Overpressure opens pressurizer PORV / safety valves"),
    ("WUP", "P", "mass_energy_relief", "PORV/safety discharge lowers RCS pressure"),
    ("WUP", "HUP", "discharge_state", "PORV/safety flow carries discharge enthalpy"),
    ("LVPZ", "P", "vapor_compression", "Pressurizer water level compresses/expands steam space"),
    # HL_A / HL_B: Subcooling definition
    ("THA", "SCMA", "subcooling_def", "Loop A hot-leg temp defines SCMA = TSAT(P) - THA"),
    ("THB", "SCMB", "subcooling_def", "Loop B hot-leg temp defines SCMB = TSAT(P) - THB"),
    # CL_A / CL_B: Pump flow ratio -> flow -> cold-leg transport
    ("RRCA", "WRCA", "flow_scaling", "Loop A flow ratio scales coolant mass flow"),
    ("WRCA", "TCA", "convection", "Loop A coolant flow governs cold-leg temperature"),
    ("RRCB", "WRCB", "flow_scaling", "Loop B flow ratio scales coolant mass flow"),
    ("WRCB", "TCB", "convection", "Loop B coolant flow governs cold-leg temperature"),
    # RCS_BULK: Break flow -> inventory -> voiding
    ("WLR", "VOL", "mass_balance", "RCS break leak depletes primary liquid volume"),
    ("VOL", "VOID", "phase_balance", "Primary liquid loss increases RCS void fraction"),
    ("VOID", "HLW", "phase_enthalpy", "RCS void fraction/steam quality shifts fluid specific enthalpy"),
    ("WLR", "HLW", "discharge_state", "RCS break flow carries specific leak enthalpy"),
    # SG_A / SG_B: Level, pressure, heat removal, and SGTR injection
    ("LSGA", "NSGA", "level_geometry", "SG-A wide-range level tracks narrow-range level"),
    ("PSGA", "QMGA", "heat_transfer_dt", "SG-A pressure sets secondary T_sat driving ΔT"),
    ("QMGA", "LSGA", "boil_off", "SG-A heat removal boils secondary water inventory"),
    ("WTRA", "LSGA", "tube_leak_ingress", "SG-A tube leak adds primary water into SG-A"),
    ("WTRA", "NSGA", "tube_leak_ingress", "SG-A tube leak raises SG-A narrow-range level"),
    ("WTRA", "PSGA", "tube_leak_pressurize", "SG-A tube leak pressurizes secondary side"),
    ("LSGB", "NSGB", "level_geometry", "SG-B wide-range level tracks narrow-range level"),
    ("PSGB", "QMGB", "heat_transfer_dt", "SG-B pressure sets secondary T_sat driving ΔT"),
    ("QMGB", "LSGB", "boil_off", "SG-B heat removal boils secondary water inventory"),
    ("WTRB", "LSGB", "tube_leak_ingress", "SG-B tube leak adds primary water into SG-B"),
    ("WTRB", "NSGB", "tube_leak_ingress", "SG-B tube leak raises SG-B narrow-range level"),
    ("WTRB", "PSGB", "tube_leak_pressurize", "SG-B tube leak pressurizes secondary side"),
    # ST_A / ST_B: Main steam flow vs MSV/ADV relief
    ("WSTA", "WRLA", "steam_relief", "Steam-line A surge/isolation triggers MSV/ADV relief"),
    ("WSTB", "WRLB", "steam_relief", "Steam-line B surge/isolation triggers MSV/ADV relief"),
    # FW_B: Feedwater line break reduces effective SG-B feedwater
    ("WFLB", "WFWB", "break_diversion", "Feedwater line break alters SG-B feedwater flow"),
    # TURB_COND: SG leakage, turbine load & secondary radiation monitors
    ("SGLK", "TBLD", "secondary_transient", "Total SG/condenser leakage couples to turbine load"),
    ("SGLK", "RM2", "steam_rad", "SG tube leakage elevates shared steam line radiation monitor RM2"),
    ("SGLK", "RM3", "offgas_rad", "SG/condenser leakage elevates condenser off-gas radiation RM3"),
    # CVCS: Charging/letdown & boron concentration
    ("WCHG", "PPM", "boron_balance", "Charging flow adjusts RCS soluble boron concentration"),
    ("WLD", "PPM", "boron_balance", "Letdown flow removes borated primary coolant"),
    # ECCS_RHR: Safety injection summation & RWST depletion
    ("WHPI", "WECS", "flow_sum", "HPI flow contributes to total ECCS/CVCS injection"),
    ("WLPI", "WECS", "flow_sum", "LPSI/RHR flow contributes to total ECCS/CVCS injection"),
    ("WCFT", "WECS", "flow_sum", "Accumulator flow contributes to total ECCS/CVCS injection"),
    ("WHPI", "TKLV", "tank_depletion", "HPI suction draws down RWST water volume"),
    ("WLPI", "TKLV", "tank_depletion", "LPSI suction draws down RWST water volume"),
    # CONT: Break energy/mass -> containment P/T/sump -> sprays/coolers -> H2 & MCCI
    ("WBK", "MBK", "time_integral", "Total break flow integrates into MBK"),
    ("WBK", "EBK", "energy_integral", "Break enthalpy flow integrates into EBK"),
    ("WBK", "PRB", "containment_pressurize", "Break steam/water release pressurizes containment"),
    ("WBK", "TRB", "containment_heatup", "Break release heats containment atmosphere"),
    ("WBK", "LWRB", "sump_accumulation", "Break water collects in containment sump"),
    ("TRB", "PRB", "ideal_gas_steam", "Containment temperature raises containment pressure"),
    ("PRBA", "PRB", "dalton_sum", "Partial air pressure contributes to total RB pressure"),
    ("PRB", "WCSP", "spray_actuation", "High RB pressure triggers containment spray"),
    ("WCSP", "PRB", "spray_depressurize", "Containment spray condenses steam and lowers PRB"),
    ("WCSP", "TRB", "spray_cooling", "Containment spray cools containment atmosphere"),
    ("WCSP", "LWRB", "sump_accumulation", "Containment spray drains into RB sump"),
    ("TRB", "QFCL", "fan_cooler", "High RB temperature increases fan cooler heat removal"),
    ("QFCL", "TRB", "fan_cooling", "Fan cooler removes heat from RB atmosphere"),
    ("PRB", "RBLK", "containment_leakage", "Containment overpressure drives leakage out of RB"),
    ("MH2", "CNH2", "concentration_def", "Hydrogen mass divided by gas volume sets RB H2 %"),
    ("MDBR", "TDBR", "debris_heating", "Corium mass in drywell drives cavity debris temp"),
    ("TDBR", "MCRT", "mcci_ablation", "Hot cavity debris ablates molten concrete"),
    ("MCRT", "MGAS", "mcci_gas", "Concrete ablation generates non-condensable CCI gas"),
    ("TDBR", "TCRT", "mcci_thermal", "Debris heat transfers to molten concrete temperature"),
    ("MGAS", "PRB", "containment_pressurize", "CCI gases raise containment pressure"),
    ("WBK", "RM1", "airborne_activity", "Break release into RB elevates containment air monitor RM1"),
    # RAD_ENV: Release rates -> off-site EAB thyroid & whole-body dose rates
    ("STRB", "DTHY", "offsite_dose", "RB release rate contributes to EAB thyroid dose"),
    ("STRB", "DWB", "offsite_dose", "RB release rate contributes to EAB whole-body dose"),
    ("STSG", "DTHY", "offsite_dose", "SG valve release contributes to EAB thyroid dose"),
    ("STSG", "DWB", "offsite_dose", "SG valve release contributes to EAB whole-body dose"),
    ("STTB", "DTHY", "offsite_dose", "Condenser release contributes to EAB thyroid dose"),
    ("STTB", "DWB", "offsite_dose", "Condenser release contributes to EAB whole-body dose"),
    ("RM4", "DTHY", "offsite_dose", "Auxiliary building airborne monitor contributes to EAB thyroid dose"),
    ("RM4", "DWB", "offsite_dose", "Auxiliary building airborne monitor contributes to EAB whole-body dose"),
)

# Directed cross-region physical transport projections:
# (source_var, target_var, parent_region_edge, mechanism_type, description)
CROSS_REGION_EDGES: tuple[tuple[str, str, str, str, str], ...] = (
    # Primary loop A circulation: CORE -> HL_A -> SG_A -> CL_A -> CORE
    ("TAVG", "THA", "CORE->HL_A", "coolant_advection", "Core outlet temp advects into Hot Leg A"),
    ("THA", "QMGA", "HL_A->SG_A", "heat_transfer", "Hot Leg A temp drives SG-A primary-to-secondary heat transfer"),
    ("SCMA", "QMGA", "HL_A->SG_A", "heat_transfer", "Hot Leg A subcooling reflects primary heat transfer regime"),
    ("QMGA", "TCA", "SG_A->CL_A", "coolant_cooling", "SG-A heat removal cools primary water into Cold Leg A"),
    ("PSGA", "TCA", "SG_A->CL_A", "saturation_coupling", "SG-A secondary temp/pressure anchors Cold Leg A return temp"),
    ("TCA", "TAVG", "CL_A->CORE", "coolant_advection", "Cold Leg A return temp enters Core"),
    ("WRCA", "RRCO", "CL_A->CORE", "flow_summation", "Loop A pump flow contributes to total core flow ratio"),
    # Primary loop B circulation: CORE -> HL_B -> SG_B -> CL_B -> CORE
    ("TAVG", "THB", "CORE->HL_B", "coolant_advection", "Core outlet temp advects into Hot Leg B (2x)"),
    ("THB", "QMGB", "HL_B->SG_B", "heat_transfer", "Hot Leg B temp drives SG-B (2x) heat transfer"),
    ("SCMB", "QMGB", "HL_B->SG_B", "heat_transfer", "Hot Leg B subcooling reflects primary heat transfer regime"),
    ("QMGB", "TCB", "SG_B->CL_B", "coolant_cooling", "SG-B heat removal cools primary water into Cold Leg B"),
    ("PSGB", "TCB", "SG_B->CL_B", "saturation_coupling", "SG-B secondary temp/pressure anchors Cold Leg B return temp"),
    ("TCB", "TAVG", "CL_B->CORE", "coolant_advection", "Cold Leg B return temp enters Core"),
    ("WRCB", "RRCO", "CL_B->CORE", "flow_summation", "Loop B pump flow contributes to total core flow ratio"),
    # Primary pressure & bulk inventory coupling: CORE <-> PRZR <-> RCS_BULK, PRZR -> HL_A/HL_B
    ("TAVG", "LVPZ", "CORE->PRZR", "thermal_expansion", "RCS thermal expansion/contraction shifts PRZR level"),
    ("TAVG", "P", "CORE->PRZR", "pressure_coupling", "RCS temperature shifts lumped primary pressure"),
    ("P", "SCMA", "PRZR->HL_A", "subcooling_coupling", "Primary pressure sets TSAT for Loop A subcooling"),
    ("TSAT", "SCMA", "PRZR->HL_A", "subcooling_coupling", "PRZR saturation temp directly enters SCMA"),
    ("P", "SCMB", "PRZR->HL_B", "subcooling_coupling", "Primary pressure sets TSAT for Loop B subcooling"),
    ("TSAT", "SCMB", "PRZR->HL_B", "subcooling_coupling", "PRZR saturation temp directly enters SCMB"),
    ("VOL", "LVCR", "RCS_BULK->CORE", "inventory_level", "RCS liquid inventory governs core water level"),
    ("VOID", "LVCR", "RCS_BULK->CORE", "void_level", "RCS void fraction lowers core water level"),
    ("QMWT", "VOID", "CORE->RCS_BULK", "boiling_void", "Core heat generates RCS voids under depressurization"),
    ("VOL", "LVPZ", "RCS_BULK->PRZR", "inventory_surge", "RCS liquid volume directly drives PRZR level"),
    ("VOID", "P", "RCS_BULK->PRZR", "steam_cushion", "RCS void expansion couples to lumped system pressure"),
    ("TAVG", "HLW", "CORE->RCS_BULK", "thermodynamic_state", "RCS coolant temperature governs primary specific enthalpy"),
    # Secondary steam & feedwater loop: SG -> ST -> TURB_COND -> FW -> SG
    ("PSGA", "WSTA", "SG_A->ST_A", "steam_generation", "SG-A pressure drives steam flow to Steam Line A"),
    ("QMGA", "WSTA", "SG_A->ST_A", "boil_off_flow", "SG-A thermal power sets steam mass generation"),
    ("PSGB", "WSTB", "SG_B->ST_B", "steam_generation", "SG-B pressure drives steam flow to Steam Line B"),
    ("QMGB", "WSTB", "SG_B->ST_B", "boil_off_flow", "SG-B thermal power sets steam mass generation"),
    ("WSTA", "TBLD", "ST_A->TURB_COND", "steam_admission", "Steam Line A flow feeds turbine load"),
    ("WSTB", "TBLD", "ST_B->TURB_COND", "steam_admission", "Steam Line B flow feeds turbine load"),
    ("TBLD", "WFWA", "TURB_COND->FW_A", "feedwater_demand", "Turbine load / steam demand drives SG-A feedwater"),
    ("TBLD", "WFWB", "TURB_COND->FW_B", "feedwater_demand", "Turbine load / steam demand drives SG-B feedwater"),
    ("WFWA", "LSGA", "FW_A->SG_A", "mass_makeup", "Feedwater A replenishes SG-A wide-range level"),
    ("WFWA", "NSGA", "FW_A->SG_A", "mass_makeup", "Feedwater A replenishes SG-A narrow-range level"),
    ("WFWA", "QMGA", "FW_A->SG_A", "subcooled_sink", "Feedwater A flow provides secondary heat sink"),
    ("WFWB", "LSGB", "FW_B->SG_B", "mass_makeup", "Feedwater B replenishes SG-B wide-range level"),
    ("WFWB", "NSGB", "FW_B->SG_B", "mass_makeup", "Feedwater B replenishes SG-B narrow-range level"),
    ("WFWB", "QMGB", "FW_B->SG_B", "subcooled_sink", "Feedwater B flow provides secondary heat sink"),
    # CVCS & ECCS_RHR -> RCS_BULK & CORE
    ("WCHG", "WECS", "CVCS->ECCS_RHR", "flow_sum", "CVCS charging flow contributes to total injection WECS"),
    ("WCHG", "VOL", "CVCS->RCS_BULK", "charging_makeup", "CVCS charging replenishes primary liquid inventory"),
    ("WLD", "VOL", "CVCS->RCS_BULK", "letdown_drain", "Letdown flow withdraws RCS inventory"),
    ("PPM", "RHBR", "CVCS->CORE", "boron_reactivity", "RCS boron concentration determines soluble boron reactivity"),
    ("WECS", "VOL", "ECCS_RHR->RCS_BULK", "safety_makeup", "Total ECCS/CVCS injection replenishes RCS inventory"),
    ("WECS", "LVCR", "ECCS_RHR->CORE", "core_reflood", "ECCS injection restores core water level"),
    ("QRHR", "TAVG", "ECCS_RHR->CORE", "decay_heat_removal", "RHR heat removal cools RCS average temperature"),
    ("WLD", "RM4", "CVCS->RAD_ENV", "aux_bldg_rad_source", "Letdown line leak in auxiliary building elevates RM4"),
    # Containment & radiological release pathways
    ("WLR", "WBK", "RCS_BULK->CONT", "break_discharge", "RCS break flow enters containment total break flow"),
    ("HLW", "EBK", "RCS_BULK->CONT", "enthalpy_discharge", "RCS leak enthalpy feeds integrated break energy"),
    ("RC87", "RM1", "RCS_BULK->CONT", "airborne_activity", "Primary coolant activity sources RB air monitor during LOCA"),
    ("RC131", "RM1", "RCS_BULK->CONT", "airborne_activity", "Primary I-131 activity sources RB air monitor during LOCA"),
    ("RC87", "RM2", "RCS_BULK->TURB_COND", "primary_secondary_rad", "Primary coolant activity leaks to steam line during SGTR"),
    ("RC131", "RM2", "RCS_BULK->TURB_COND", "primary_secondary_rad", "Primary I-131 leaks to steam line during SGTR"),
    ("WUP", "WBK", "PRZR->CONT", "relief_discharge", "PRZR PORV/safety flow enters containment"),
    ("HUP", "EBK", "PRZR->CONT", "enthalpy_discharge", "PRZR discharge enthalpy feeds integrated break energy"),
    ("WFLB", "WBK", "FW_B->CONT", "break_discharge", "Feedwater break discharges into containment"),
    ("FRCL", "RC87", "CORE->RCS_BULK", "fission_product_release", "Cladding failure releases coolant radioactivity"),
    ("FRCL", "RC131", "CORE->RCS_BULK", "fission_product_release", "Cladding failure releases I-131 into primary coolant"),
    ("FRZR", "MH2", "CORE->CONT", "hydrogen_source", "Core Zr oxidation generates containment hydrogen mass"),
    ("RM1", "STRB", "CONT->RAD_ENV", "release_coupling", "Containment airborne activity sets RB release rate"),
    ("RBLK", "STRB", "CONT->RAD_ENV", "release_coupling", "Containment leak mass drives RB radiation release"),
    ("WRLA", "STSG", "ST_A->RAD_ENV", "steam_release_rad", "SG-A relief valve releases steam-line radioactivity"),
    ("WRLB", "STSG", "ST_B->RAD_ENV", "steam_release_rad", "SG-B relief valve releases steam-line radioactivity"),
    ("RM2", "STSG", "TURB_COND->RAD_ENV", "release_coupling", "Steam line radiation couples to SG valve release rate"),
    ("RM3", "STTB", "TURB_COND->RAD_ENV", "release_coupling", "Condenser off-gas monitor tracks condenser release rate"),
    # Direct SGTR cross-boundary leak pathways (marked as direct-leak-involved)
    ("WTRA", "VOL", "SG_A->RCS_BULK", "sgtr_primary_loss", "SG-A tube rupture drains primary RCS liquid volume"),
    ("WTRA", "P", "SG_A->PRZR", "sgtr_depressurization", "SG-A tube rupture depressurizes primary RCS"),
    ("WTRA", "SGLK", "SG_A->TURB_COND", "sgtr_total_leak", "SG-A tube rupture contributes to total SG leakage"),
    ("WTRA", "RM2", "SG_A->TURB_COND", "sgtr_rad_transport", "SG-A tube rupture carries primary activity to steam line"),
    ("WTRA", "RM3", "SG_A->TURB_COND", "sgtr_rad_transport", "SG-A tube rupture carries activity to condenser off-gas"),
    ("WTRB", "VOL", "SG_B->RCS_BULK", "sgtr_primary_loss", "SG-B tube rupture drains primary RCS liquid volume"),
    ("WTRB", "P", "SG_B->PRZR", "sgtr_depressurization", "SG-B tube rupture depressurizes primary RCS"),
    ("WTRB", "SGLK", "SG_B->TURB_COND", "sgtr_total_leak", "SG-B tube rupture contributes to total SG leakage"),
    ("WTRB", "RM2", "SG_B->TURB_COND", "sgtr_rad_transport", "SG-B tube rupture carries primary activity to steam line"),
    ("WTRB", "RM3", "SG_B->TURB_COND", "sgtr_rad_transport", "SG-B tube rupture carries activity to condenser off-gas"),
)


def load_stage1_variable_audit() -> dict[str, dict[str, object]]:
    """Load Stage 1 variable audit metadata keyed by column name."""
    audit_path = STAGE1_PROCESSED_DIR / "variable_audit.csv"
    out: dict[str, dict[str, object]] = {}
    if not audit_path.exists():
        return out
    with audit_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            col = row["column"]
            out[col] = {
                "col_index": int(row["col_index"]),
                "audit_role": row["audit_role"],
                "allowed_in_stage1_model": row["allowed_in_model"] == "True",
                "varies_in_sgtr_main_window": row["varies_in_main_window"] == "True",
                "loop_scale_divisor": float(row["loop_scale_divisor"]),
                "stage1_graph_node": row["graph_node"] or None,
                "stage1_graph_slot": row["graph_slot"] or None,
            }
    return out


def build_variable_nodes_catalog() -> list[dict[str, object]]:
    """Build deterministic metadata entries for all 96 non-TIME operational variables."""
    audit = load_stage1_variable_audit()
    stage1_nodes_set = set(STAGE1_GRAPH_NODES)
    region_side_map = {str(n["id"]): str(n["side"]) for n in REGION_NODES}
    region_sub_map = {str(n["id"]): str(n["subsystem"]) for n in REGION_NODES}

    # Build ordered list matching CSV column order (col_index 2..97)
    ordered_vars = [col for col in VARIABLE_META.keys() if col != "TIME"]
    assert len(ordered_vars) == 96, f"Expected 96 non-TIME vars, got {len(ordered_vars)}"
    assert set(ordered_vars) == set(VAR_TO_NODE.keys()), "Mismatch between VARIABLE_META and VAR_TO_NODE"
    assert set(ordered_vars) == set(VAR_SLOT.keys()), "Mismatch between VARIABLE_META and VAR_SLOT"

    # Lookup A/B partner
    pair_partner: dict[str, dict[str, object]] = {}
    for va, vb, na, nb, slot, sa, sb, skind in SYMMETRIC_AB_PAIRS:
        pair_partner[va] = {"partner": vb, "partner_node": nb, "scale_self": sa, "scale_partner": sb, "symmetry_kind": skind}
        pair_partner[vb] = {"partner": va, "partner_node": na, "scale_self": sb, "scale_partner": sa, "symmetry_kind": skind}

    nodes: list[dict[str, object]] = []
    for idx, col in enumerate(ordered_vars):
        meta_region, unit, desc = VARIABLE_META[col]
        parent_node = VAR_TO_NODE[col]
        a_info = audit.get(col, {})
        is_direct_leak = col in DIRECT_LEAK_VARS
        is_stage1_forbidden = col in FORBIDDEN_DIRECT_LEAK
        nodes.append(
            {
                "id": col,
                "var_index": idx,
                "csv_col_index": a_info.get("col_index", idx + 2),
                "parent_region": parent_node,
                "raw_meta_region": meta_region,
                "subsystem": region_sub_map[parent_node],
                "side": region_side_map[parent_node],
                "slot": VAR_SLOT[col],
                "unit": unit,
                "description": desc,
                "is_direct_leak": is_direct_leak,
                "is_stage1_forbidden_leak": is_stage1_forbidden,
                "safe_non_leak": not is_direct_leak,
                "in_stage1_12node_graph": (parent_node in stage1_nodes_set) and (col in STAGE1_NODE_CHANNEL_MAP),
                "audit_role": a_info.get("audit_role", "unknown"),
                "allowed_in_stage1_model": bool(a_info.get("allowed_in_stage1_model", False)),
                "varies_in_sgtr_main_window": bool(a_info.get("varies_in_sgtr_main_window", False)),
                "loop_scale_divisor": float(a_info.get("loop_scale_divisor", 1.0)),
                "symmetric_ab_pair": pair_partner.get(col),
            }
        )
    return nodes
