"""Export a trajectory-level FLB observability replay using the frozen Stage 4 ranker."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from run_s4_4_error_and_alignment_audit import (
    load_special_scenarios,
    load_zl27_edges,
    preextract_special_with_fallback,
)
from s4_config import STAGE4_OUTPUTS_DIR, STAGE4_PROCESSED_DIR
from s4_ranker import (
    LAG_CAP_STEPS,
    NO_BREACH_STEP,
    load_stage4_scales_and_truth,
    rank_with_ve5_lagcap,
)

DT_S = 10.0  # Native cadence of the pinned NPPAD FLB trajectories.
CHANNELS = ("TRB", "PRB", "WFWA", "WFWB")
GRAPH_KEY = "main_skeleton_plus_hyp__P2_sink_acyclic"
AUDITED_EDGE = ("WFWB", "TRB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=STAGE4_OUTPUTS_DIR / "s4_4_flb_replay.csv",
    )
    args = parser.parse_args()

    samples = load_special_scenarios()["FLB"]
    var86, _, scales, truth = load_stage4_scales_and_truth()
    truth["FLB"] = {"root_var_set": ["WFWA", "WFWB"], "strict_single_var": "WFWB"}
    frozen = json.loads((STAGE4_PROCESSED_DIR / "s4_2_frozen_graphs.json").read_text(encoding="utf-8"))
    baseline = json.loads((STAGE4_PROCESSED_DIR / "train533_baseline_var86.json").read_text(encoding="utf-8"))
    arms = {
        "A0_no_graph": [],
        "A7_60s": [tuple(pair) for pair in frozen["frozen_graphs_60s"][GRAPH_KEY]["directed_edges"]],
        "A7_600s": [tuple(pair) for pair in frozen["frozen_graphs_600s"][GRAPH_KEY]["directed_edges"]],
        "ZL27": load_zl27_edges(),
    }

    rows = []
    for n_points in (6, 50):
        cache = preextract_special_with_fallback(samples, var86, scales, baseline["variables"], n_points)
        for method, edges in arms.items():
            predictions = rank_with_ve5_lagcap(cache, var86, truth, edges, use_graph=bool(edges), use_priors=True)
            edge_present = AUDITED_EDGE in edges
            for item, pred in zip(cache, predictions, strict=True):
                sample = item["sample"]
                steps = item["onset_step"]
                anchor = float(sample["anchor_time_s"])
                delta_steps = None
                if steps["TRB"] < NO_BREACH_STEP and steps["WFWB"] < NO_BREACH_STEP:
                    delta_steps = steps["TRB"] - steps["WFWB"]
                lag_passes = delta_steps is not None and 0 <= delta_steps <= LAG_CAP_STEPS
                rows.append({
                    "trajectory_id": sample["trajectory_id"],
                    "group_id": sample["group_id"],
                    "severity_pct": sample["severity_pct"],
                    "method": method,
                    "observation_points": n_points,
                    "anchor_time_s": anchor,
                    **{
                        f"{v.lower()}_onset_s": anchor + DT_S * steps[v] if steps[v] < NO_BREACH_STEP else None
                        for v in CHANNELS
                    },
                    "trb_minus_wfwb_steps": delta_steps,
                    "wfwb_to_trb_edge_present": int(edge_present),
                    "wfwb_to_trb_lag_passes": int(lag_passes),
                    "wfwb_to_trb_eligible": int(edge_present and lag_passes),
                    "top1_var": pred["top1_var"],
                    "top3_vars": pred["top3_vars"],
                    "rank_feedwater_set": pred["rank_set"],
                    "rank_wfwb": pred["rank_strict"],
                    "feedwater_hit_at_1": int(pred["hit1_set"]),
                    "feedwater_hit_at_3": int(pred["hit3_set"]),
                })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows for {len(samples)} FLB trajectories to {args.output}")


if __name__ == "__main__":
    main()
