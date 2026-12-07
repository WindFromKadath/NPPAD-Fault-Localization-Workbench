"""Frozen constants, event templates, and schema definitions for Stage 6."""
from __future__ import annotations

import re

PROTOCOL_VERSION = "s6-event-verification-v1"
ANON_SALT = "stage6-nppad-v1"
STRATIFIED_SEED = 20261207
STRATIFIED_ZERO_EVENT_SAMPLE = 60

# Boundary and key diagnostic channels included in every Stage 6 online evidence packet
# to allow checking pre-scram onset signatures and containment release counter-evidence.
KEY_BOUNDARY_VARS = (
    "TRB", "PRB", "PRBA", "LWRB", "RM1", "WSTA", "WUP",
    "P", "PWNT", "RHRD", "VOL", "LVPZ",
    "NSGA", "NSGB", "QMGA", "QMGB", "RM3", "RM4", "TBLD", "WLD", "WFWB", "WFWA",
    "WHPI", "WECS",
)

CONTAINMENT_RELEASE_VARS = ("TRB", "PRB", "PRBA", "LWRB", "RM1")
SHARED_HPSI_EVENT_TYPES = frozenset({
    "scram_low_rx_press",
    "reactor_scram",
    "hpsi_start_low_rx_press",
    "hpi_pump_position",
    "ctmt_vent_valve_position",
})

# 12 representative smoke-test traces spanning RI shared-HPSI, LOCA, LR, RW, LOCAC,
# and zero-early-event classes (SGATR, SGBTR, FLB, LLB, SLBIC).
SMOKE_TRACE_IDS = (
    "RI_m056",    # test, early scram+HPSI, online wrong (VOL vs RHRD)
    "RI_m050",    # dev/train, early scram+HPSI
    "RI_m078",    # test, early scram+HPSI, online wrong (VOL vs RHRD)
    "LOCA_020",   # test, early scram at 159s, online wrong (PWNT vs VOL)
    "LOCA_050",   # early scram+HPSI+spray, online hit (VOL)
    "LOCAC_050",  # early scram+HPSI, online hit (VOL)
    "LR_091",     # test, early SRV at 120s, online wrong (QMGB vs TBLD)
    "RW_050",     # early high-flux scram, online hit (RHRD)
    "SGATR_050",  # zero early events (no_early_event)
    "SGBTR_050",  # zero early events, online wrong
    "FLB_050",    # zero early events (late event at 222s excluded)
    "LLB_050",    # zero early events, online hit
)

# Regex line pattern for PCTRAN Transient Report timestamped rows.
REPORT_LINE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*sec,\s*(.+?)\s*$")

# Verified 9 standard non-Malfunction early event templates across all 991 trajectories.
EVENT_TEMPLATES = (
    (
        "scram_low_rx_press",
        re.compile(r"^Scram\s+Lo\s+RX\s+Press\s*(\d+(?:\.\d+)?)\s*bar$", re.I),
        "reactor_protection_system",
        "scram_trip_low_rcs_pressure",
        "P",
        "negative",
    ),
    (
        "scram_high_flux",
        re.compile(r"^Scram\s+High\s+Flux\s*(\d+(?:\.\d+)?)\s*%$", re.I),
        "reactor_protection_system",
        "scram_trip_high_neutron_flux",
        "PWNT",
        "positive",
    ),
    (
        "reactor_scram",
        re.compile(r"^Reactor\s+Scram$", re.I),
        "reactor_protection_system",
        "reactor_scram_executed",
        "PWNT",
        "negative",
    ),
    (
        "hpsi_start_low_rx_press",
        re.compile(r"^HPSI\s+start\s+low\s+RX\s+Press\s*(\d+(?:\.\d+)?)\s*bar$", re.I),
        "eccs_hpsi",
        "hpsi_actuation_low_rcs_pressure",
        "P",
        "negative",
    ),
    (
        "hpi_pump_position",
        re.compile(r"^HPI\s+Pump\s*#(\d+)\s+Position\s+Change:\s*(\d+(?:\.\d+)?)%$", re.I),
        "eccs_hpi_pump",
        "pump_position_change",
        "WHPI",
        "positive",
    ),
    (
        "ctmt_vent_valve_position",
        re.compile(r"^Ctmt\s+Vent\s+Valve\s*#(\d+)\s+Position\s+Change:\s*(\d+(?:\.\d+)?)%$", re.I),
        "containment_isolation",
        "vent_valve_position_change",
        "P",
        "negative",
    ),
    (
        "rbs_pump_position",
        re.compile(r"^RBS\s+Pump\s*#(\d+)\s+Position\s+Change:\s*(\d+(?:\.\d+)?)%$", re.I),
        "containment_spray_rbs",
        "pump_position_change",
        "PRB",
        "positive",
    ),
    (
        "ctmt_spray_starts",
        re.compile(r"^Ctmt\s+Spray\s+Starts\s*(\d+(?:\.\d+)?)\s*bar$", re.I),
        "containment_spray_system",
        "spray_actuation_high_ctmt_pressure",
        "PRB",
        "positive",
    ),
    (
        "safety_relief_valve_position",
        re.compile(r"^(?:PZR\s+)?Safety\s+Relief\s+Valve\s*#(\d+)\s+Position\s+Change:\s*(\d+(?:\.\d+)?)%$", re.I),
        "secondary_or_pzr_srv",
        "relief_valve_position_change",
        "PSGA",
        "positive",
    ),
)

VALID_EVENT_AVAILABILITY = ("has_early_events", "no_early_event", "no_anchor")
VALID_EDGE_VERDICTS = ("supported", "conflicted", "insufficient_evidence")
VALID_PRECEDENCE = (
    "anomaly_before_event",
    "simultaneous_or_ambiguous",
    "event_before_anomaly",
    "no_breach",
)

# Forbidden substrings that must never appear inside model-facing evidence packets.
FORBIDDEN_PACKET_TOKENS = (
    "Transient Report.txt",
    "Malfunction",
    "SGATR", "SGBTR", "LOCAC", "SLBIC", "LOCA_", "FLB_", "LLB_", "RI_m", "RW_", "LR_",
)
