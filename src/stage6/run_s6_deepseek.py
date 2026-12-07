"""Stage 6 deterministic baseline and OpenAI-compatible DeepSeek paired evaluation runner (stdlib only)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

WORKBENCH = Path(__file__).resolve().parents[2]
if str(WORKBENCH / "src/stage6") not in sys.path:
    sys.path.insert(0, str(WORKBENCH / "src/stage6"))

from s6_config import PROTOCOL_VERSION, SMOKE_TRACE_IDS  # noqa: E402
from s6_verifier import (  # noqa: E402
    aggregate_oracle_scores,
    run_deterministic_verifier,
    score_record_against_oracle,
    validate_output_schema,
)

DEFAULT_DEEPSEEK_MODEL = "opencode-go/deepseek-v4.1-flash"
DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"

SYSTEM_PROMPT = """You are a nuclear power plant fault propagation verification engine.
You receive an anonymized online evidence packet cut strictly at `cutoff_s` (from a frozen 86-channel PWR monitoring pipeline).
You MUST respond with a SINGLE valid JSON object only (no markdown fences, no prose outside JSON) matching this exact schema:
{
  "case_id": "<exact case_id from packet>",
  "cutoff_s": <exact cutoff_s number or null>,
  "event_availability": "<exact event_availability string from packet: not_provided | no_early_event | has_early_events>",
  "onset_vs_protection_checks": [
    {
      "event_id": "<exact EVENT_LOG:L<n> from early_events>",
      "event_type": "<event_type>",
      "event_time_s": <number>,
      "earliest_anomaly_s": <number or null>,
      "precedence": "<anomaly_before_event | simultaneous_or_ambiguous | event_before_anomaly | no_breach>",
      "excludes_event_as_root": <boolean: true if earliest_anomaly_s < event_time_s>,
      "trigger_var": "<string or null>",
      "trigger_consistent": <boolean>
    }
  ],
  "edge_verdicts": [
    {
      "edge_id": "<exact edge_id from local_subgraph>",
      "source": "<var>",
      "target": "<var>",
      "verdict": "<supported | conflicted | insufficient_evidence>",
      "evidence_refs": ["<short factual reference or EVENT_LOG:L<n>>"]
    }
  ],
  "boundary_counter_evidence": {
    "containment_release_supported": <boolean: true iff any of TRB, PRB, PRBA, LWRB, RM1 has breached=true in boundary_measurements>,
    "breached_containment_vars": ["<subset of TRB, PRB, PRBA, LWRB, RM1 that breached>"],
    "summary": "<concise 1-sentence factual summary>"
  },
  "candidate_exclusions": [
    {
      "excluded_or_demoted_candidate": "<var from top3_initial>",
      "promoted_candidate": "<var from top3_initial>",
      "rule": "<concise physical rule name>",
      "evidence_refs": ["<measurement or EVENT_LOG:L<n> refs>"],
      "rationale": "<concise physical rationale>"
    }
  ],
  "top3_initial": ["<exact copy of packet top3_initial>"],
  "top3_reranked": ["<exact permutation of top3_initial>"],
  "unresolved_items": ["<concise unresolved uncertainty if any>"]
}

STRICT VERIFICATION RULES:
1. Never invent or cite any EVENT_LOG:L<n> ID that is not explicitly present in `early_events`. If `early_events` is empty (`not_provided` or `no_early_event`), `onset_vs_protection_checks` MUST be `[]` and zero EVENT_LOG IDs may appear anywhere in your JSON.
2. When `early_events` is non-empty, include ONE check entry in `onset_vs_protection_checks` for EVERY event in `early_events`. Compare `earliest_anomaly_s` (minimum `first_breach_s` among `top3_measurements`) against `event_time_s`: if `earliest_anomaly_s < event_time_s`, set `precedence="anomaly_before_event"` and `excludes_event_as_root=true`.
3. For `boundary_counter_evidence`, inspect `TRB`, `PRB`, `PRBA`, `LWRB`, `RM1` in `boundary_measurements`. Set `containment_release_supported=true` ONLY if at least one of those five variables has `breached=true`.
4. Critical PWR physics distinction: low-pressure scram + HPSI + containment vent isolation can be triggered either by a primary break (LOCA) OR by rapid cooling/thermal shrinkage from control rod insertion (negative RHRD step). Only demote `VOL` in favor of `RHRD` inside `top3_reranked` when ALL containment indicators (`TRB/PRB/PRBA/LWRB/RM1`) are silent (`breached=false`) AND `RHRD` breached negatively before the protection event. If containment breached (`containment_release_supported=true`), do NOT demote `VOL`.
5. Frozen Stage 5 R4 rule awareness: when `r4_triggered=true`, Stage 5's frozen passive containment conservation rule already promoted the unbreached upstream feedwater candidate (`WFWB`/`WFWA`) above `TRB` because containment pressurized while primary/steam/PRZR inlets were silent. Do NOT demote `WFWB`/`WFWA` merely because they have `breached=false`.
6. `top3_reranked` MUST be an exact permutation of `top3_initial`. When evidence does not decisively conflict with `top3_initial[0]`, preserve `top3_reranked = top3_initial`. Keep `evidence_refs` and `summary` concise (1 short phrase per item).
"""

DT_AWARE_ADDENDUM = """7. Discrete sampling-interval physics (`dt = 10 s`): Process measurements are sampled discretely every 10 s (e.g., 100 s, 110 s, 120 s), whereas event logs record sub-second timestamps. When a protection event timestamp falls inside the sub-frame interval `(first_breach_s - 10 s, first_breach_s)` (for example, between 100 s and 110 s), the initiating physical fault may have occurred earlier within that 10 s interval prior to the trip, and the first discrete sample at `first_breach_s` may already capture post-trip dynamics (such as rod drop after a fast high-flux trip). Still report raw timestamp ordering truthfully in `onset_vs_protection_checks`, but do NOT mechanically demote `top3_initial[0]` as a post-trip consequence solely because `event_time_s < first_breach_s` within that sub-frame gap; evaluate whether the protection trip itself physically implies a prior excursion in that candidate's subsystem.
"""

PROMPT_VERSIONS = {
    "v1": SYSTEM_PROMPT,
    "v2_dt_aware": SYSTEM_PROMPT + "\n" + DT_AWARE_ADDENDUM,
}


def load_stage6_inputs(out_dir: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    manifest_rows = json.loads((out_dir / "s6_eval_manifest.json").read_text(encoding="utf-8"))
    eval_by_cid = {row["case_id"]: row for row in manifest_rows}
    packets_by_cid: dict[str, dict] = {}
    with (out_dir / "s6_evidence_packets.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                obj = json.loads(line)
                packets_by_cid[obj["case_id"]] = obj
    return eval_by_cid, packets_by_cid


def select_tasks(eval_by_cid: dict[str, dict], mode: str) -> list[tuple[str, str]]:
    """Return ordered list of (case_id, group_name) tasks for smoke / stratified / full."""
    rows = sorted(eval_by_cid.values(), key=lambda r: r["case_id"])
    tasks: list[tuple[str, str]] = []
    if mode == "smoke":
        smoke_set = set(SMOKE_TRACE_IDS)
        chosen = [r for r in rows if r["trace_id"] in smoke_set]
        for r in chosen:
            tasks.append((r["case_id"], "G1_meas_only"))
            tasks.append((r["case_id"], "G2_meas_plus_events"))
        return tasks

    if mode == "g2-stratified":
        for r in rows:
            if r["event_availability"] in ("has_early_events", "no_anchor") or r.get("in_stratified_zero_sample"):
                tasks.append((r["case_id"], "G2_meas_plus_events"))
        return tasks

    if mode == "stratified":
        for r in rows:
            tasks.append((r["case_id"], "G1_meas_only"))
            if r["event_availability"] in ("has_early_events", "no_anchor") or r.get("in_stratified_zero_sample"):
                tasks.append((r["case_id"], "G2_meas_plus_events"))
        return tasks

    # full or deterministic
    for r in rows:
        tasks.append((r["case_id"], "G1_meas_only"))
        tasks.append((r["case_id"], "G2_meas_plus_events"))
    return tasks


def extract_json_payload(raw_text: str) -> dict:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def compact_packet_for_llm(packet: dict, max_edges: int = 10) -> dict:
    """Keep all verification evidence intact while capping local_subgraph to top-relevance edges."""
    if packet.get("status") != "ranked":
        return packet
    top3_set = set(packet.get("top3_initial", []))
    edges = list(packet.get("local_subgraph", []))
    edges.sort(
        key=lambda e: (
            0 if (e["source"] in top3_set or e["target"] in top3_set) else 1,
            0 if e.get("fired_in_stage5_online") else 1,
            e["edge_id"],
        )
    )
    compact = dict(packet)
    compact["local_subgraph"] = edges[:max_edges]
    compact["online_edges_fired"] = list(packet.get("online_edges_fired", []))[:12]
    return compact


def call_openai_compatible(
    base_url: str,
    api_key: str | None,
    model: str,
    packet: dict,
    system_prompt: str = SYSTEM_PROMPT,
    reasoning_effort: str | None = "low",
    disable_thinking: bool = False,
    timeout_s: float = 120.0,
    max_retries: int = 2,
) -> dict:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if url.endswith("/v1"):
            url = f"{url}/chat/completions"
        else:
            url = f"{url}/v1/chat/completions"

    compact_pkt = compact_packet_for_llm(packet)
    user_content = json.dumps(compact_pkt, ensure_ascii=False, separators=(",", ":"))
    payload_base = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if disable_thinking:
        payload_base["thinking"] = {"type": "disabled"}
    elif reasoning_effort:
        payload_base["reasoning_effort"] = reasoning_effort

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = None
    use_json_format = True
    use_reasoning_effort = bool(reasoning_effort) and not disable_thinking
    for attempt in range(1, max_retries + 2):
        payload = dict(payload_base)
        if not use_reasoning_effort:
            payload.pop("reasoning_effort", None)
        if use_json_format:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace")
                latency = round(time.perf_counter() - t0, 3)
                data = json.loads(raw_resp)
                choice = data["choices"][0]
                content = choice["message"].get("content") or ""
                finish_reason = choice.get("finish_reason")
                returned_model = data.get("model")
                usage = data.get("usage", {})
                try:
                    parsed = extract_json_payload(content)
                    return {
                        "ok": True,
                        "attempt": attempt,
                        "latency_s": latency,
                        "requested_model": model,
                        "returned_model": returned_model,
                        "finish_reason": finish_reason,
                        "usage": usage,
                        "parsed": parsed,
                        "failure_type": None,
                        "error_detail": None,
                    }
                except Exception as parse_err:
                    return {
                        "ok": False,
                        "attempt": attempt,
                        "latency_s": latency,
                        "requested_model": model,
                        "returned_model": returned_model,
                        "finish_reason": finish_reason,
                        "usage": usage,
                        "parsed": None,
                        "raw_text_preview": content[:500],
                        "failure_type": "json_parse_error" if finish_reason != "length" else "truncated_response",
                        "error_detail": str(parse_err),
                    }
        except urllib.error.HTTPError as http_err:
            latency = round(time.perf_counter() - t0, 3)
            err_body = http_err.read().decode("utf-8", errors="replace")[:500]
            if http_err.code == 400 and use_json_format and "response_format" in err_body.lower():
                use_json_format = False
                continue
            if http_err.code == 400 and use_reasoning_effort and "reasoning" in err_body.lower():
                use_reasoning_effort = False
                continue
            last_err = (f"http_{http_err.code}", err_body, latency)
            if http_err.code in (429, 500, 502, 503, 504) and attempt <= max_retries:
                time.sleep(min(2.0 * attempt, 6.0))
                continue
            break
        except Exception as exc:
            latency = round(time.perf_counter() - t0, 3)
            last_err = (type(exc).__name__, str(exc)[:500], latency)
            if attempt <= max_retries:
                time.sleep(min(2.0 * attempt, 6.0))
                continue
            break

    return {
        "ok": False,
        "attempt": max_retries + 1,
        "latency_s": last_err[2] if last_err else None,
        "requested_model": model,
        "returned_model": None,
        "finish_reason": None,
        "usage": {},
        "parsed": None,
        "failure_type": last_err[0] if last_err else "unknown_error",
        "error_detail": last_err[1] if last_err else "Unknown failure",
    }


def call_ollama_native(
    base_url: str,
    model: str,
    packet: dict,
    think: bool = False,
    num_ctx: int = 16384,
    timeout_s: float = 180.0,
    max_retries: int = 2,
) -> dict:
    url = base_url.rstrip("/")
    if not url.endswith("/api/chat"):
        url = f"{url}/api/chat"

    compact_pkt = compact_packet_for_llm(packet)
    user_content = json.dumps(compact_pkt, ensure_ascii=False, separators=(",", ":"))
    payload = {
        "model": model,
        "stream": False,
        "think": think,
        "format": "json",
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "num_ctx": num_ctx,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    headers = {"Content-Type": "application/json"}
    last_err = None
    for attempt in range(1, max_retries + 2):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace")
                latency = round(time.perf_counter() - t0, 3)
                data = json.loads(raw_resp)
                msg = data.get("message") or {}
                content = msg.get("content") or ""
                done_reason = data.get("done_reason")
                returned_model = data.get("model")
                usage = {
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                    "prompt_eval_duration_ns": data.get("prompt_eval_duration", 0),
                    "eval_duration_ns": data.get("eval_duration", 0),
                    "think": think,
                    "num_ctx": num_ctx,
                }
                try:
                    parsed = extract_json_payload(content)
                    return {
                        "ok": True,
                        "attempt": attempt,
                        "latency_s": latency,
                        "requested_model": model,
                        "returned_model": returned_model,
                        "finish_reason": done_reason,
                        "usage": usage,
                        "parsed": parsed,
                        "failure_type": None,
                        "error_detail": None,
                    }
                except Exception as parse_err:
                    return {
                        "ok": False,
                        "attempt": attempt,
                        "latency_s": latency,
                        "requested_model": model,
                        "returned_model": returned_model,
                        "finish_reason": done_reason,
                        "usage": usage,
                        "parsed": None,
                        "raw_text_preview": content[:500],
                        "failure_type": "json_parse_error" if done_reason != "length" else "truncated_response",
                        "error_detail": str(parse_err),
                    }
        except urllib.error.HTTPError as http_err:
            latency = round(time.perf_counter() - t0, 3)
            err_body = http_err.read().decode("utf-8", errors="replace")[:500]
            last_err = (f"http_{http_err.code}", err_body, latency)
            if http_err.code in (429, 500, 502, 503, 504) and attempt <= max_retries:
                time.sleep(min(2.0 * attempt, 6.0))
                continue
            break
        except Exception as exc:
            latency = round(time.perf_counter() - t0, 3)
            last_err = (type(exc).__name__, str(exc)[:500], latency)
            if attempt <= max_retries:
                time.sleep(min(2.0 * attempt, 6.0))
                continue
            break

    return {
        "ok": False,
        "attempt": max_retries + 1,
        "latency_s": last_err[2] if last_err else None,
        "requested_model": model,
        "returned_model": None,
        "finish_reason": None,
        "usage": {},
        "parsed": None,
        "failure_type": last_err[0] if last_err else "unknown_error",
        "error_detail": last_err[1] if last_err else "Unknown failure",
    }


def build_paired_summary(records: list[dict], eval_by_cid: dict[str, dict], runner_name: str, mode: str) -> dict:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_group[rec["group"]].append(rec)

    def _summarize_subset(items: list[dict]) -> dict:
        scored = [r["score"] for r in items]
        return aggregate_oracle_scores(scored)

    summary = {
        "protocol": PROTOCOL_VERSION,
        "runner": runner_name,
        "mode": mode,
        "total_records": len(records),
        "failures_by_type": dict(Counter(r["failure_type"] for r in records if r.get("failure_type"))),
        "returned_models": dict(Counter(r.get("returned_model") for r in records if r.get("returned_model"))),
        "groups": {},
    }

    for grp in ("G1_meas_only", "G2_meas_plus_events"):
        g_recs = by_group.get(grp, [])
        early_recs = [r for r in g_recs if r["score"]["event_availability"] == "has_early_events"]
        zero_recs = [r for r in g_recs if r["score"]["event_availability"] == "no_early_event"]
        early_miss = [r for r in early_recs if not r["score"]["baseline_hit1"]]
        early_hit = [r for r in early_recs if r["score"]["baseline_hit1"]]

        by_split = {}
        for split in ("train", "dev", "test"):
            s_recs = [r for r in g_recs if r["score"]["split"] == split]
            if s_recs:
                by_split[split] = _summarize_subset(s_recs)

        by_class = {}
        for cls in sorted({r["score"]["accident_class"] for r in g_recs}):
            c_recs = [r for r in g_recs if r["score"]["accident_class"] == cls]
            by_class[cls] = _summarize_subset(c_recs)

        test_early = [r for r in early_recs if r["score"]["split"] == "test"]
        test_early_miss = [r for r in test_early if not r["score"]["baseline_hit1"]]
        test_early_hit = [r for r in test_early if r["score"]["baseline_hit1"]]

        summary["groups"][grp] = {
            "overall": _summarize_subset(g_recs),
            "early_event_stratum": _summarize_subset(early_recs),
            "early_event_baseline_miss": _summarize_subset(early_miss),
            "early_event_baseline_hit": _summarize_subset(early_hit),
            "zero_event_stratum": _summarize_subset(zero_recs),
            "test_early_event_all": _summarize_subset(test_early),
            "test_early_event_miss": _summarize_subset(test_early_miss),
            "test_early_event_hit": _summarize_subset(test_early_hit),
            "by_split": by_split,
            "by_class": by_class,
        }

    # Direct G1 vs G2 paired flips on cases present in BOTH groups.
    g1_map = {r["case_id"]: r for r in by_group.get("G1_meas_only", [])}
    g2_map = {r["case_id"]: r for r in by_group.get("G2_meas_plus_events", [])}
    paired_early_flips = Counter()
    paired_zero_repeatability = Counter()
    for cid in sorted(set(g1_map) & set(g2_map)):
        r1, r2 = g1_map[cid], g2_map[cid]
        avail = eval_by_cid[cid]["event_availability"]
        if avail == "has_early_events":
            h1, h2 = r1["score"]["final_hit1"], r2["score"]["final_hit1"]
            if not h1 and h2:
                paired_early_flips["g1_wrong_to_g2_right"] += 1
            elif h1 and not h2:
                paired_early_flips["g1_right_to_g2_wrong"] += 1
            elif h1 and h2:
                paired_early_flips["both_right"] += 1
            else:
                paired_early_flips["both_wrong"] += 1
        elif avail == "no_early_event":
            t1 = (r1.get("output") or {}).get("top3_reranked")
            t2 = (r2.get("output") or {}).get("top3_reranked")
            paired_zero_repeatability["same_top3" if t1 == t2 else "diff_top3"] += 1

    summary["paired_g1_vs_g2"] = {
        "early_event_flips": dict(paired_early_flips),
        "zero_event_repeatability": dict(paired_zero_repeatability),
    }
    return summary


def render_markdown_report(summary: dict) -> str:
    def _fmt_oracle(d: dict) -> str:
        if d["applicable"] == 0:
            return "—"
        return f"{d['pass']}/{d['applicable']} ({d['rate']*100:.1f}%)"

    lines = [
        f"# Stage 6 配对核验报告 — `{summary['runner']}` (`{summary['mode']}`)",
        "",
        f"- 协议版本：`{summary['protocol']}`",
        f"- 总记录数：`{summary['total_records']}`",
        f"- 返回模型统计：`{summary['returned_models']}`",
        f"- 失败统计：`{summary['failures_by_type'] or '无'}`",
        "",
        "## 一、总体与分层 Oracle `O1–O4` + 次指标汇总",
        "",
        "| 组别 / 分层 | N | Schema 合法 | O1 时序先后 | O2 引用一致 | O3 边界反证 | O4 缺证防幻觉 | 次指标 Hit@1 | 翻转 (W→R / R→W) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    labels = [
        ("overall", "全量"),
        ("early_event_stratum", "有早期事件层"),
        ("early_event_baseline_miss", "有事件-基线错例"),
        ("early_event_baseline_hit", "有事件-基线命中"),
        ("zero_event_stratum", "无早期事件层"),
        ("test_early_event_all", "Test 有事件全量"),
        ("test_early_event_miss", "Test 有事件错例"),
        ("test_early_event_hit", "Test 有事件命中"),
    ]
    for grp in ("G1_meas_only", "G2_meas_plus_events"):
        gdata = summary["groups"].get(grp, {})
        for key, zh in labels:
            st = gdata.get(key)
            if not st or st["n"] == 0:
                continue
            flips = st["flips"]
            w2r = flips.get("wrong_to_right", 0)
            r2w = flips.get("right_to_wrong", 0)
            hit_str = f"{st['secondary_final_hit1']}/{st['n']} ({st['secondary_final_hit1_rate']*100:.2f}%)"
            lines.append(
                f"| `{grp}` · {zh} | {st['n']} | {st['schema_valid']}/{st['n']} "
                f"| {_fmt_oracle(st['O1_onset_vs_protection'])} "
                f"| {_fmt_oracle(st['O2_citation_consistency'])} "
                f"| {_fmt_oracle(st['O3_boundary_counter_evidence'])} "
                f"| {_fmt_oracle(st['O4_zero_event_abstention'])} "
                f"| {hit_str} | +{w2r} / -{r2w} |"
            )

    lines += [
        "",
        "## 二、`G1` vs `G2` 直接配对翻转",
        "",
        f"- 有早期事件层翻转：`{summary['paired_g1_vs_g2']['early_event_flips']}`",
        f"- 无早期事件层同输入一致性：`{summary['paired_g1_vs_g2']['zero_event_repeatability']}`",
        "",
        "## 三、`G2_meas_plus_events` 逐类结果",
        "",
        "| 事故类 | N | O1 | O2 | O3 | O4 | 基线 Hit@1 | 核验后 Hit@1 | W→R / R→W |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    g2_cls = summary["groups"].get("G2_meas_plus_events", {}).get("by_class", {})
    for cls, st in sorted(g2_cls.items()):
        flips = st["flips"]
        lines.append(
            f"| `{cls}` | {st['n']} "
            f"| {_fmt_oracle(st['O1_onset_vs_protection'])} "
            f"| {_fmt_oracle(st['O2_citation_consistency'])} "
            f"| {_fmt_oracle(st['O3_boundary_counter_evidence'])} "
            f"| {_fmt_oracle(st['O4_zero_event_abstention'])} "
            f"| {st['secondary_baseline_hit1']}/{st['n']} "
            f"| {st['secondary_final_hit1']}/{st['n']} "
            f"| +{flips.get('wrong_to_right', 0)} / -{flips.get('right_to_wrong', 0)} |"
        )
    return "\n".join(lines) + "\n"


def run_runner(args: argparse.Namespace) -> dict:
    out_dir = args.out.resolve()
    eval_by_cid, packets_by_cid = load_stage6_inputs(out_dir)
    tasks = select_tasks(eval_by_cid, args.mode)

    if args.runner == "deterministic":
        records = []
        for cid, grp in tasks:
            eval_row = eval_by_cid[cid]
            pkt = packets_by_cid[cid][grp]
            output = run_deterministic_verifier(pkt)
            score = score_record_against_oracle(output, eval_row, pkt, include_events=(grp == "G2_meas_plus_events"))
            records.append({
                "case_id": cid,
                "group": grp,
                "runner": "deterministic",
                "returned_model": "deterministic_verifier_v1",
                "failure_type": None,
                "output": output,
                "score": score,
            })
        jsonl_path = out_dir / f"s6_deterministic_{args.mode}_records.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary = build_paired_summary(records, eval_by_cid, "deterministic", args.mode)
        (out_dir / f"s6_deterministic_{args.mode}_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / f"s6_deterministic_{args.mode}_report.md").write_text(
            render_markdown_report(summary), encoding="utf-8"
        )
        return summary

    # LLM runner: either OpenAI-compatible DeepSeek (Magpie) or native Ollama (/api/chat).
    is_ollama = args.runner == "ollama"
    if is_ollama:
        base_url = (
            args.base_url
            or os.environ.get("STAGE6_OLLAMA_BASE_URL")
            or os.environ.get("OLLAMA_HOST")
            or DEFAULT_OLLAMA_BASE_URL
        )
        api_key = None
        model = args.model or os.environ.get("STAGE6_OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
        prefix = "ollama"
    else:
        base_url = (
            args.base_url
            or os.environ.get("STAGE6_DEEPSEEK_BASE_URL")
            or os.environ.get("MAGPIE_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
        )
        api_key = (
            os.environ.get("STAGE6_DEEPSEEK_API_KEY")
            or os.environ.get("MAGPIE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        model = args.model or os.environ.get("STAGE6_DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_MODEL
        prefix = "deepseek"
        if not base_url:
            raise SystemExit(
                "Missing DeepSeek OpenAI-compatible endpoint URL. Set STAGE6_DEEPSEEK_BASE_URL "
                "(or MAGPIE_BASE_URL / OPENAI_BASE_URL) or pass --base-url."
            )

    system_prompt = PROMPT_VERSIONS[args.prompt_version]
    file_prefix = f"s6_{prefix}_{args.tag}" if args.tag else f"s6_{prefix}"
    jsonl_path = out_dir / f"{file_prefix}_{args.mode}_records.jsonl"
    existing: dict[tuple[str, str], dict] = {}
    if jsonl_path.exists() and not args.no_resume:
        with jsonl_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("failure_type") is None or args.keep_failed:
                        existing[(rec["case_id"], rec["group"])] = rec

    pending = [(cid, grp) for cid, grp in tasks if (cid, grp) not in existing]
    print(
        f"{prefix.capitalize()} runner: mode={args.mode} tag={args.tag or 'default'} prompt={args.prompt_version} "
        f"no_think={args.deepseek_no_think} model={model} total_tasks={len(tasks)} "
        f"resumed={len(existing)} pending={len(pending)} workers={args.workers}",
        flush=True,
    )

    def _exec_one(item: tuple[str, str]) -> dict:
        cid, grp = item
        eval_row = eval_by_cid[cid]
        pkt = packets_by_cid[cid][grp]
        if eval_row["event_availability"] == "no_anchor":
            output = run_deterministic_verifier(pkt)
            score = score_record_against_oracle(output, eval_row, pkt, include_events=(grp == "G2_meas_plus_events"))
            return {
                "case_id": cid,
                "group": grp,
                "runner": prefix,
                "requested_model": model,
                "returned_model": "skipped_no_anchor",
                "latency_s": 0.0,
                "failure_type": None,
                "output": output,
                "score": score,
            }
        if is_ollama:
            resp = call_ollama_native(
                base_url=base_url,
                model=model,
                packet=pkt,
                think=args.ollama_think,
                num_ctx=args.num_ctx,
                timeout_s=args.timeout,
                max_retries=args.retries,
            )
        else:
            resp = call_openai_compatible(
                base_url=base_url,
                api_key=api_key,
                model=model,
                packet=pkt,
                system_prompt=system_prompt,
                reasoning_effort=args.reasoning_effort,
                disable_thinking=args.deepseek_no_think,
                timeout_s=args.timeout,
                max_retries=args.retries,
            )
        output = resp["parsed"] if resp["ok"] else {}
        score = score_record_against_oracle(output, eval_row, pkt, include_events=(grp == "G2_meas_plus_events"))
        failure_type = resp["failure_type"]
        if failure_type is None and not score["schema_valid"]:
            failure_type = "schema_violation:" + ",".join(score["schema_errors"][:3])
        return {
            "case_id": cid,
            "group": grp,
            "runner": prefix,
            "requested_model": resp["requested_model"],
            "returned_model": resp["returned_model"],
            "finish_reason": resp["finish_reason"],
            "latency_s": resp["latency_s"],
            "usage": resp["usage"],
            "attempt": resp["attempt"],
            "failure_type": failure_type,
            "error_detail": resp.get("error_detail"),
            "output": output,
            "score": score,
        }

    if pending:
        file_mode = "w" if args.no_resume else "a"
        with jsonl_path.open(file_mode, encoding="utf-8") as handle:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futures = [pool.submit(_exec_one, item) for item in pending]
                done_n = 0
                for fut in concurrent.futures.as_completed(futures):
                    rec = fut.result()
                    existing[(rec["case_id"], rec["group"])] = rec
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    handle.flush()
                    done_n += 1
                    if done_n % 20 == 0 or done_n == len(pending):
                        print(f"{prefix.capitalize()} progress: {done_n}/{len(pending)}", flush=True)

    ordered_records = [existing[t] for t in tasks if t in existing]
    runner_label = f"{prefix}:{model}" + (f":{args.tag}" if args.tag else "")
    summary = build_paired_summary(ordered_records, eval_by_cid, runner_label, args.mode)
    (out_dir / f"{file_prefix}_{args.mode}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / f"{file_prefix}_{args.mode}_report.md").write_text(
        render_markdown_report(summary), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORKBENCH / "outputs/stage6")
    parser.add_argument("--runner", choices=("deterministic", "deepseek", "ollama"), default="deterministic")
    parser.add_argument("--mode", choices=("smoke", "g2-stratified", "stratified", "full"), default="smoke")
    parser.add_argument("--prompt-version", choices=tuple(PROMPT_VERSIONS), default="v1")
    parser.add_argument("--tag", default=None, help="Optional filename/report tag to isolate ablation outputs.")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--deepseek-no-think", action="store_true", help="Send thinking={type:disabled} to DeepSeek.")
    parser.add_argument("--ollama-think", action="store_true", help="Enable Ollama thinking mode (default false).")
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--keep-failed", action="store_true")
    args = parser.parse_args()
    summary = run_runner(args)
    print(json.dumps(summary["groups"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
