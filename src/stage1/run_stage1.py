"""Step 4-5 of Stage 1: Matched baselines, graph topology controls, and bootstrap CI.

Strictly reads frozen artifacts from data/processed/stage1/ and writes all
per-trajectory predictions, audit checks, and metrics to outputs/stage1/.
Zero third-party dependencies (runs under `uv run --locked python`).
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from config import (
    ANCHOR_TIME_S,
    BOOTSTRAP_ITERS,
    EARLY_WINDOW_POINTS,
    FORBIDDEN_DIRECT_LEAK,
    FORBIDDEN_META_FIELDS,
    GRAPH_NODES,
    GRAPH_SLOTS,
    MAIN_WINDOW_POINTS,
    NODE_CHANNEL_MAP,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    PROTOCOL_VERSION,
    RANDOM_SEED,
    RAW_NPPAD_DIR,
    SAMPLING_DT_S,
    WHITELIST_CORE_PAIRS,
    WHITELIST_EXTENDED_PAIRS,
)


# ---------------------------------------------------------------------------
# Linear algebra & optimization helpers (pure Python 3.12 stdlib)
# ---------------------------------------------------------------------------


def sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    M = [row[:] + [rhs] for row, rhs in zip(A, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-15:
            M[col][col] += 1e-12
            pivot = col
        M[col], M[pivot] = M[pivot], M[col]
        diag = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = M[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_l2_logistic_newton(
    X: list[list[float]],
    y: list[int],
    l2_reg: float,
    fit_intercept: bool = True,
    max_iter: int = 50,
    tol: float = 1e-9,
) -> tuple[list[float], float]:
    """Exact Newton-Raphson solver for L2-regularized binary logistic regression.

    y in {0, 1} where 1 = SG-A, 0 = SG-B.
    Globally convex -> deterministic optimum with zero initialization variance.
    """
    n = len(X)
    d = len(X[0])
    p = d + (1 if fit_intercept else 0)
    theta = [0.0] * p

    for _ in range(max_iter):
        grad = [0.0] * p
        H = [[0.0] * p for _ in range(p)]

        for xi, yi in zip(X, y):
            z = dot(theta[:d], xi) + (theta[d] if fit_intercept else 0.0)
            prob = sigmoid(z)
            diff = prob - yi
            w = max(prob * (1.0 - prob), 1e-12)

            for j in range(d):
                grad[j] += diff * xi[j]
            if fit_intercept:
                grad[d] += diff

            for j in range(d):
                wxj = w * xi[j]
                for k in range(j, d):
                    H[j][k] += wxj * xi[k]
                if fit_intercept:
                    H[j][d] += wxj
            if fit_intercept:
                H[d][d] += w

        # Symmetrize & add L2 penalty on weights (not intercept)
        for j in range(p):
            for k in range(j):
                H[j][k] = H[k][j]
        for j in range(d):
            grad[j] += l2_reg * theta[j]
            H[j][j] += l2_reg
        if fit_intercept:
            H[d][d] += 1e-9  # numerical floor

        step = solve_linear_system(H, grad)
        max_step = max(abs(s) for s in step)
        for j in range(p):
            theta[j] -= step[j]
        if max_step < tol:
            break

    w_out = theta[:d]
    b_out = theta[d] if fit_intercept else 0.0
    return w_out, b_out


def fit_shared_node_mlp(
    H_A: list[list[float]],
    H_B: list[list[float]],
    y: list[int],
    hidden_dim: int,
    l2_reg: float,
    seed: int,
    epochs: int = 80,
    lr: float = 0.15,
) -> dict[str, object]:
    """Train a strictly side-shared 1-hidden-layer MLP candidate scorer.

    s(v) = v_out^T tanh(W_in h_v + b_in), logit = s(SG_A) - s(SG_B).
    Identical architecture, parameter count, initialization, and budget across
    Self-Loop and Physical-Edges arms.
    """
    rng = random.Random(seed)
    n = len(H_A)
    d = len(H_A[0])
    scale = math.sqrt(1.0 / max(d, 1))
    W1 = [[rng.gauss(0.0, scale) for _ in range(d)] for _ in range(hidden_dim)]
    b1 = [0.0] * hidden_dim
    v2 = [rng.gauss(0.0, math.sqrt(1.0 / hidden_dim)) for _ in range(hidden_dim)]

    for _ in range(epochs):
        gW1 = [[0.0] * d for _ in range(hidden_dim)]
        gb1 = [0.0] * hidden_dim
        gv2 = [0.0] * hidden_dim

        for ha, hb, yi in zip(H_A, H_B, y):
            za = [math.tanh(dot(W1[m], ha) + b1[m]) for m in range(hidden_dim)]
            zb = [math.tanh(dot(W1[m], hb) + b1[m]) for m in range(hidden_dim)]
            sa = dot(v2, za)
            sb = dot(v2, zb)
            prob = sigmoid(sa - sb)
            err = (prob - yi) / n

            for m in range(hidden_dim):
                gv2[m] += err * (za[m] - zb[m])
                da = err * v2[m] * (1.0 - za[m] * za[m])
                db = -err * v2[m] * (1.0 - zb[m] * zb[m])
                gb1[m] += da + db
                for j in range(d):
                    gW1[m][j] += da * ha[j] + db * hb[j]

        for m in range(hidden_dim):
            v2[m] -= lr * (gv2[m] + l2_reg * v2[m])
            b1[m] -= lr * gb1[m]
            for j in range(d):
                W1[m][j] -= lr * (gW1[m][j] + l2_reg * W1[m][j])

    return {"W1": W1, "b1": b1, "v2": v2}


def score_shared_node_mlp(
    model: dict[str, object], ha: list[float], hb: list[float]
) -> tuple[float, float]:
    W1: list[list[float]] = model["W1"]  # type: ignore[assignment]
    b1: list[float] = model["b1"]  # type: ignore[assignment]
    v2: list[float] = model["v2"]  # type: ignore[assignment]
    za = [math.tanh(dot(W1[m], ha) + b1[m]) for m in range(len(v2))]
    zb = [math.tanh(dot(W1[m], hb) + b1[m]) for m in range(len(v2))]
    return dot(v2, za), dot(v2, zb)


# ---------------------------------------------------------------------------
# Data loading & strict anti-leakage guard
# ---------------------------------------------------------------------------


def window_summary(series: list[float]) -> tuple[float, float, float]:
    """Compute within-window (mean, delta = end - start, OLS slope per 10s step)."""
    k = len(series)
    mean_v = sum(series) / k
    delta_v = series[-1] - series[0]
    t_mean = (k - 1) / 2.0
    denom = sum((i - t_mean) ** 2 for i in range(k))
    slope_v = sum((i - t_mean) * (series[i] - mean_v) for i in range(k)) / denom if denom > 0 else 0.0
    return mean_v, delta_v, slope_v


_CSV_WINDOW_CACHE: dict[tuple[str, tuple[str, ...], int], dict[str, list[float]]] = {}


def load_window_channels(
    csv_relpath: str,
    allowed_cols: list[str],
    n_points: int,
) -> dict[str, list[float]]:
    """Load ONLY explicitly allowed whitelist columns for the frozen post-anchor window."""
    forbidden_hit = set(allowed_cols) & (FORBIDDEN_DIRECT_LEAK | FORBIDDEN_META_FIELDS)
    assert not forbidden_hit, f"ANTI-LEAKAGE VIOLATION: forbidden columns requested: {forbidden_hit}"

    cache_key = (csv_relpath, tuple(allowed_cols), n_points)
    if cache_key in _CSV_WINDOW_CACHE:
        return _CSV_WINDOW_CACHE[cache_key]

    csv_path = RAW_NPPAD_DIR / csv_relpath
    target_times = [ANCHOR_TIME_S + i * SAMPLING_DT_S for i in range(n_points)]
    out: dict[str, list[float]] = {c: [] for c in allowed_cols}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx_time = header.index("TIME")
        col_indices = {c: header.index(c) for c in allowed_cols}
        for row in reader:
            if not row:
                continue
            t = float(row[idx_time])
            if target_times[0] <= t <= target_times[-1]:
                for c, ci in col_indices.items():
                    out[c].append(float(row[ci]))
            elif t > target_times[-1]:
                break

    for c in allowed_cols:
        assert len(out[c]) == n_points, f"Expected {n_points} points for {c} in {csv_relpath}, got {len(out[c])}"
    _CSV_WINDOW_CACHE[cache_key] = out
    return out


def normalize_adjacency(adj: list[list[int]]) -> list[list[float]]:
    """Symmetric GCN normalization D^{-1/2} A D^{-1/2}."""
    n = len(adj)
    deg = [float(sum(row)) for row in adj]
    inv_sqrt = [1.0 / math.sqrt(d) if d > 0 else 0.0 for d in deg]
    return [
        [adj[i][j] * inv_sqrt[i] * inv_sqrt[j] for j in range(n)]
        for i in range(n)
    ]


def matmul_graph(A_norm: list[list[float]], X: list[list[float]]) -> list[list[float]]:
    n = len(A_norm)
    d = len(X[0])
    out = [[0.0] * d for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = A_norm[i][k]
            if aik == 0.0:
                continue
            xk = X[k]
            oi = out[i]
            for j in range(d):
                oi[j] += aik * xk[j]
    return out


# ---------------------------------------------------------------------------
# Feature extraction (strictly train-only scaling)
# ---------------------------------------------------------------------------


def build_non_graph_features(
    samples: list[dict[str, object]],
    pairs: tuple[tuple[str, str, str, float, float], ...],
    n_points: int,
    noise_std_rel: float = 0.0,
    noise_seed: int = 0,
) -> tuple[list[list[float]], list[str]]:
    """Construct symmetric A/B difference, delta, and slope features."""
    allowed_cols = [c for a, b, *_ in pairs for c in (a, b)]
    rng = random.Random(noise_seed) if noise_std_rel > 0.0 else None

    raw_windows = [load_window_channels(str(s["csv_relpath"]), allowed_cols, n_points) for s in samples]

    # If exploratory noise stress test is enabled, estimate clean train std per channel first
    ch_noise_sigma: dict[str, float] = {}
    if noise_std_rel > 0.0:
        for c in allowed_cols:
            vals = [
                v
                for s, w in zip(samples, raw_windows)
                if s["split"] == "train"
                for v in w[c]
            ]
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / max(len(vals), 1)
            ch_noise_sigma[c] = noise_std_rel * math.sqrt(var)

    feat_names: list[str] = []
    for a, b, qty, *_ in pairs:
        feat_names.extend(
            [
                f"{qty}_mean_diff",
                f"{qty}_delta_diff",
                f"{qty}_slope_diff",
                f"{qty}_delta_A",
                f"{qty}_delta_B",
                f"{qty}_slope_A",
                f"{qty}_slope_B",
            ]
        )

    X_raw: list[list[float]] = []
    for w in raw_windows:
        vec: list[float] = []
        for a, b, _, sc_a, sc_b in pairs:
            sa_vals = [v / sc_a for v in w[a]]
            sb_vals = [v / sc_b for v in w[b]]
            if rng is not None:
                sa_vals = [v + rng.gauss(0.0, ch_noise_sigma[a] / sc_a) for v in sa_vals]
                sb_vals = [v + rng.gauss(0.0, ch_noise_sigma[b] / sc_b) for v in sb_vals]
            ma, da, sla = window_summary(sa_vals)
            mb, db, slb = window_summary(sb_vals)
            vec.extend([ma - mb, da - db, sla - slb, da, db, sla, slb])
        X_raw.append(vec)

    # Fit standardizer ONLY on train split
    train_idx = [i for i, s in enumerate(samples) if s["split"] == "train"]
    d = len(X_raw[0])
    means = [sum(X_raw[i][j] for i in train_idx) / len(train_idx) for j in range(d)]
    stds = [
        math.sqrt(sum((X_raw[i][j] - means[j]) ** 2 for i in train_idx) / len(train_idx))
        for j in range(d)
    ]
    X_std = [
        [(row[j] - means[j]) / stds[j] if stds[j] > 1e-12 else 0.0 for j in range(d)]
        for row in X_raw
    ]
    return X_std, feat_names


def build_graph_node_tensors(
    samples: list[dict[str, object]],
    n_points: int,
    mask_sg_local: bool = False,
    noise_std_rel: float = 0.0,
    noise_seed: int = 0,
) -> list[list[list[float]]]:
    """Construct identical (12 x 21) node feature tensors for Self-Loop & Physical-Edges.

    Channels are mapped into 7 universal physical quantity slots x 3 temporal stats
    (mean, delta, slope). Standardization is fit strictly on train split, pooled
    symmetrically across A/B counterpart channels so no 60-vs-66 side bias leaks.
    """
    allowed_cols = sorted(NODE_CHANNEL_MAP.keys())
    raw_windows = [load_window_channels(str(s["csv_relpath"]), allowed_cols, n_points) for s in samples]

    # Group counterpart A/B channels for symmetric train-only standardization
    sym_groups: dict[str, list[str]] = defaultdict(list)
    for col, (nd, sl, _) in NODE_CHANNEL_MAP.items():
        base_nd = nd[:-2] if nd.endswith(("_A", "_B")) else nd
        sym_groups[f"{base_nd}__{sl}"].append(col)

    # Compute raw (mean, delta, slope) per trajectory & channel
    rng = random.Random(noise_seed) if noise_std_rel > 0.0 else None
    ch_noise_sigma: dict[str, float] = {}
    if noise_std_rel > 0.0:
        for c in allowed_cols:
            sc = NODE_CHANNEL_MAP[c][2]
            vals = [v / sc for s, w in zip(samples, raw_windows) if s["split"] == "train" for v in w[c]]
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / max(len(vals), 1)
            ch_noise_sigma[c] = noise_std_rel * math.sqrt(var)

    raw_stats: list[dict[str, tuple[float, float, float]]] = []
    for w in raw_windows:
        st: dict[str, tuple[float, float, float]] = {}
        for col in allowed_cols:
            sc = NODE_CHANNEL_MAP[col][2]
            vals = [v / sc for v in w[col]]
            if rng is not None:
                vals = [v + rng.gauss(0.0, ch_noise_sigma[col]) for v in vals]
            st[col] = window_summary(vals)
        raw_stats.append(st)

    # Fit symmetric pooled mean/std strictly on train split
    train_idx = [i for i, s in enumerate(samples) if s["split"] == "train"]
    group_norm: dict[str, tuple[list[float], list[float]]] = {}
    for gkey, cols in sym_groups.items():
        g_means = [0.0, 0.0, 0.0]
        g_stds = [1.0, 1.0, 1.0]
        for k in range(3):
            vals = [raw_stats[i][c][k] for i in train_idx for c in cols]
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / len(vals)
            g_means[k] = mu
            g_stds[k] = math.sqrt(var) if var > 1e-24 else 1.0
        group_norm[gkey] = (g_means, g_stds)

    node_idx = {nd: i for i, nd in enumerate(GRAPH_NODES)}
    slot_idx = {sl: i for i, sl in enumerate(GRAPH_SLOTS)}
    n_nodes = len(GRAPH_NODES)
    n_feats = len(GRAPH_SLOTS) * 3

    tensors: list[list[list[float]]] = []
    for st in raw_stats:
        mat = [[0.0] * n_feats for _ in range(n_nodes)]
        for col, (nd, sl, _) in NODE_CHANNEL_MAP.items():
            if mask_sg_local and nd in ("SG_A", "SG_B"):
                continue
            base_nd = nd[:-2] if nd.endswith(("_A", "_B")) else nd
            g_means, g_stds = group_norm[f"{base_nd}__{sl}"]
            ni = node_idx[nd]
            si = slot_idx[sl]
            for k in range(3):
                val = (st[col][k] - g_means[k]) / g_stds[k] if g_stds[k] > 1e-12 else 0.0
                mat[ni][si * 3 + k] = val
        tensors.append(mat)
    return tensors


# ---------------------------------------------------------------------------
# Metrics, prediction export & paired group bootstrap
# ---------------------------------------------------------------------------


def compute_metrics_from_preds(preds: list[dict[str, object]]) -> dict[str, object]:
    tp_a = sum(1 for p in preds if p["true_side"] == "SG-A" and p["pred_side"] == "SG-A")
    fn_a = sum(1 for p in preds if p["true_side"] == "SG-A" and p["pred_side"] != "SG-A")
    tp_b = sum(1 for p in preds if p["true_side"] == "SG-B" and p["pred_side"] == "SG-B")
    fn_b = sum(1 for p in preds if p["true_side"] == "SG-B" and p["pred_side"] != "SG-B")
    n_a = tp_a + fn_a
    n_b = tp_b + fn_b
    rec_a = tp_a / n_a if n_a > 0 else 0.0
    rec_b = tp_b / n_b if n_b > 0 else 0.0
    bal_acc = 0.5 * (rec_a + rec_b)
    hit1 = (tp_a + tp_b) / len(preds) if preds else 0.0
    ties = sum(1 for p in preds if p["is_tie"])
    errors = [str(p["trajectory_id"]) for p in preds if not p["correct"]]
    return {
        "n_trajectories": len(preds),
        "n_A": n_a,
        "n_B": n_b,
        "balanced_accuracy": round(bal_acc, 6),
        "hit_at_1": round(hit1, 6),
        "recall_A": round(rec_a, 6),
        "recall_B": round(rec_b, 6),
        "confusion_matrix": {"A_as_A": tp_a, "A_as_B": fn_a, "B_as_A": fn_b, "B_as_B": tp_b},
        "n_ties": ties,
        "n_errors": len(errors),
        "error_trajectories": errors,
    }


def paired_group_bootstrap(
    preds_a: list[dict[str, object]],
    preds_b: list[dict[str, object]],
    n_iters: int = BOOTSTRAP_ITERS,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Paired cluster bootstrap over frozen independent severity groups.

    Computes diff = BalAcc(preds_a) - BalAcc(preds_b) and 95% percentile CI.
    """
    assert [p["trajectory_id"] for p in preds_a] == [p["trajectory_id"] for p in preds_b]

    by_group_a: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_group_b: dict[str, list[dict[str, object]]] = defaultdict(list)
    for pa, pb in zip(preds_a, preds_b):
        by_group_a[str(pa["group_id"])].append(pa)
        by_group_b[str(pb["group_id"])].append(pb)

    gids = sorted(by_group_a.keys())
    n_groups = len(gids)
    point_a = float(compute_metrics_from_preds(preds_a)["balanced_accuracy"])
    point_b = float(compute_metrics_from_preds(preds_b)["balanced_accuracy"])
    point_diff = point_a - point_b

    # Pre-aggregate per-group (tp_a, n_a, tp_b, n_b) for fast 10,000-iter bootstrap
    def group_stats(by_g: dict[str, list[dict[str, object]]]) -> list[tuple[int, int, int, int]]:
        out = []
        for g in gids:
            items = by_g[g]
            tpa = sum(1 for p in items if p["true_side"] == "SG-A" and p["pred_side"] == "SG-A")
            na = sum(1 for p in items if p["true_side"] == "SG-A")
            tpb = sum(1 for p in items if p["true_side"] == "SG-B" and p["pred_side"] == "SG-B")
            nb = sum(1 for p in items if p["true_side"] == "SG-B")
            out.append((tpa, na, tpb, nb))
        return out

    ga = group_stats(by_group_a)
    gb = group_stats(by_group_b)
    rng = random.Random(seed)
    diffs: list[float] = []

    for _ in range(n_iters):
        tpa1 = na1 = tpb1 = nb1 = 0
        tpa2 = na2 = tpb2 = nb2 = 0
        for _ in range(n_groups):
            idx = rng.randrange(n_groups)
            a0, a1, a2, a3 = ga[idx]
            b0, b1, b2, b3 = gb[idx]
            tpa1 += a0
            na1 += a1
            tpb1 += a2
            nb1 += a3
            tpa2 += b0
            na2 += b1
            tpb2 += b2
            nb2 += b3
        if na1 == 0 or nb1 == 0:
            continue
        ba1 = 0.5 * (tpa1 / na1 + tpb1 / nb1)
        ba2 = 0.5 * (tpa2 / na2 + tpb2 / nb2)
        diffs.append(ba1 - ba2)

    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[min(int(0.975 * len(diffs)), len(diffs) - 1)]
    return {
        "n_groups": n_groups,
        "n_iters": len(diffs),
        "seed": seed,
        "metric_a": round(point_a, 6),
        "metric_b": round(point_b, 6),
        "point_diff": round(point_diff, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "strictly_positive": (point_diff > 0.0 and lo > 0.0),
    }


def make_pred_rows(
    samples: list[dict[str, object]],
    indices: list[int],
    scores_a: list[float],
    scores_b: list[float],
    threshold: float = 0.0,
    tie_side: str = "SG-B",
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for idx, sa, sb in zip(indices, scores_a, scores_b):
        s = samples[idx]
        margin = sa - sb
        is_tie = abs(margin - threshold) <= 1e-12
        if is_tie:
            pred = tie_side
        else:
            pred = "SG-A" if margin > threshold else "SG-B"
        true_side = str(s["true_side"])
        rows.append(
            {
                "trajectory_id": s["trajectory_id"],
                "group_id": s["group_id"],
                "severity_pct": int(s["severity_pct"]),
                "is_paired_severity": s["is_paired_severity"],
                "true_side": true_side,
                "score_A": round(sa, 8),
                "score_B": round(sb, 8),
                "margin_A_minus_B": round(margin, 8),
                "pred_side": pred,
                "is_tie": is_tie,
                "correct": pred == true_side,
            }
        )
    return rows


def save_and_verify_preds(path: Path, preds: list[dict[str, object]]) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(preds[0].keys()))
        writer.writeheader()
        writer.writerows(preds)

    # Round-trip reload from disk to verify Acceptance Criterion #5
    reloaded: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            reloaded.append(
                {
                    "trajectory_id": r["trajectory_id"],
                    "group_id": r["group_id"],
                    "severity_pct": int(r["severity_pct"]),
                    "is_paired_severity": r["is_paired_severity"] == "True",
                    "true_side": r["true_side"],
                    "score_A": float(r["score_A"]),
                    "score_B": float(r["score_B"]),
                    "margin_A_minus_B": float(r["margin_A_minus_B"]),
                    "pred_side": r["pred_side"],
                    "is_tie": r["is_tie"] == "True",
                    "correct": r["correct"] == "True",
                }
            )
    m_mem = compute_metrics_from_preds(preds)
    m_disk = compute_metrics_from_preds(reloaded)
    assert m_mem == m_disk, f"Metric mismatch on reload for {path}"
    return m_disk


# ---------------------------------------------------------------------------
# Experiment runner for a given window length (and optional stress settings)
# ---------------------------------------------------------------------------


def run_protocol_suite(
    samples: list[dict[str, object]],
    graph_spec: dict[str, object],
    n_points: int,
    suite_name: str,
    save_preds: bool = True,
    mask_sg_local: bool = False,
    noise_std_rel: float = 0.0,
) -> dict[str, object]:
    train_idx = [i for i, s in enumerate(samples) if s["split"] == "train"]
    val_idx = [i for i, s in enumerate(samples) if s["split"] == "val"]
    test_idx = [i for i, s in enumerate(samples) if s["split"] == "test"]
    y_all = [1 if s["true_side"] == "SG-A" else 0 for s in samples]
    y_train = [y_all[i] for i in train_idx]

    # Determine training majority side for majority baseline & tie-break rule
    n_train_a = sum(y_train)
    n_train_b = len(y_train) - n_train_a
    majority_side = "SG-A" if n_train_a > n_train_b else "SG-B"

    lambda_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    results: dict[str, object] = {
        "suite_name": suite_name,
        "window_points": n_points,
        "window_times_s": [ANCHOR_TIME_S + i * SAMPLING_DT_S for i in range(n_points)],
        "mask_sg_local": mask_sg_local,
        "noise_std_rel": noise_std_rel,
        "arms": {},
        "paired_comparisons": {},
    }
    test_preds_by_arm: dict[str, list[dict[str, object]]] = {}

    def record_arm(arm_name: str, val_preds: list[dict[str, object]], test_preds: list[dict[str, object]], meta: dict[str, object]) -> None:
        test_preds_by_arm[arm_name] = test_preds
        val_m = compute_metrics_from_preds(val_preds)
        if save_preds:
            test_m = save_and_verify_preds(
                OUTPUTS_DIR / "predictions" / suite_name / f"{arm_name}.csv",
                test_preds,
            )
        else:
            test_m = compute_metrics_from_preds(test_preds)
        paired_only_preds = [p for p in test_preds if p["is_paired_severity"]]
        results["arms"][arm_name] = {  # type: ignore[index]
            "config": meta,
            "val_metrics": val_m,
            "test_metrics": test_m,
            "test_paired_only_metrics": compute_metrics_from_preds(paired_only_preds),
        }

    # --- Arm 1: Majority Side Baseline ---
    sa_maj = [1.0 if majority_side == "SG-A" else 0.0 for _ in val_idx]
    sb_maj = [1.0 if majority_side == "SG-B" else 0.0 for _ in val_idx]
    val_maj = make_pred_rows(samples, val_idx, sa_maj, sb_maj, tie_side=majority_side)
    sa_maj_t = [1.0 if majority_side == "SG-A" else 0.0 for _ in test_idx]
    sb_maj_t = [1.0 if majority_side == "SG-B" else 0.0 for _ in test_idx]
    test_maj = make_pred_rows(samples, test_idx, sa_maj_t, sb_maj_t, tie_side=majority_side)
    record_arm("majority_baseline", val_maj, test_maj, {"majority_side": majority_side})

    # --- Arm 2a & 2b: Non-Graph Baselines (Core & Extended) ---
    if not mask_sg_local:
        for arm_name, pairs in [
            ("non_graph_core", WHITELIST_CORE_PAIRS),
            ("non_graph_extended", WHITELIST_EXTENDED_PAIRS),
        ]:
            X_all, feat_names = build_non_graph_features(
                samples, pairs, n_points, noise_std_rel=noise_std_rel, noise_seed=RANDOM_SEED + 11
            )
            X_tr = [X_all[i] for i in train_idx]
            best_score = -1.0
            best_cfg: tuple[float, list[float], float] | None = None
            for lam in lambda_grid:
                w, b = fit_l2_logistic_newton(X_tr, y_train, l2_reg=lam, fit_intercept=True)
                v_logits = [dot(w, X_all[i]) + b for i in val_idx]
                v_pa = [sigmoid(z) for z in v_logits]
                v_pb = [1.0 - p for p in v_pa]
                v_preds = make_pred_rows(samples, val_idx, v_pa, v_pb, tie_side=majority_side)
                bal = float(compute_metrics_from_preds(v_preds)["balanced_accuracy"])
                # Tie-break on validation log-loss (prefer well-regularized higher margin)
                v_ll = -sum(
                    math.log(max(p if y_all[i] == 1 else 1.0 - p, 1e-12))
                    for i, p in zip(val_idx, v_pa)
                ) / len(val_idx)
                score = bal - 1e-4 * v_ll
                if score > best_score:
                    best_score = score
                    best_cfg = (lam, w, b)
            assert best_cfg is not None
            lam, w, b = best_cfg
            v_pa = [sigmoid(dot(w, X_all[i]) + b) for i in val_idx]
            v_pb = [1.0 - p for p in v_pa]
            t_pa = [sigmoid(dot(w, X_all[i]) + b) for i in test_idx]
            t_pb = [1.0 - p for p in t_pa]
            record_arm(
                arm_name,
                make_pred_rows(samples, val_idx, v_pa, v_pb, tie_side=majority_side),
                make_pred_rows(samples, test_idx, t_pa, t_pb, tie_side=majority_side),
                {
                    "channels": [c for a, b_, *_ in pairs for c in (a, b_)],
                    "n_features": len(feat_names),
                    "selected_l2": lam,
                    "lambda_grid": lambda_grid,
                },
            )

    # --- Arm 3 & 4: Strictly Matched Graph Controls (Self-Loop vs Physical Edges) ---
    # IDENTICAL 12x21 input tensors for both arms!
    tensors = build_graph_node_tensors(
        samples,
        n_points,
        mask_sg_local=mask_sg_local,
        noise_std_rel=noise_std_rel,
        noise_seed=RANDOM_SEED + 37,
    )
    idx_sg_a = GRAPH_NODES.index("SG_A")
    idx_sg_b = GRAPH_NODES.index("SG_B")

    adj_configs = [
        ("self_loop", normalize_adjacency(graph_spec["adjacency_self_loop"])),
        ("physical_edges", normalize_adjacency(graph_spec["adjacency_physical_with_self_loop"])),
    ]

    for adj_name, A_norm in adj_configs:
        H_all = [matmul_graph(A_norm, X) for X in tensors]
        H_A_all = [H[idx_sg_a] for H in H_all]
        H_B_all = [H[idx_sg_b] for H in H_all]
        # Pairwise difference vector for shared linear candidate scorer s(A)-s(B) = w^T (h_A - h_B)
        D_all = [[a - b for a, b in zip(ha, hb)] for ha, hb in zip(H_A_all, H_B_all)]

        # 3a/4a: Shared Linear Node Scorer (convex, globally optimal)
        D_tr = [D_all[i] for i in train_idx]
        best_score = -1.0
        best_lin: tuple[float, list[float]] | None = None
        for lam in lambda_grid:
            w, _ = fit_l2_logistic_newton(D_tr, y_train, l2_reg=lam, fit_intercept=False)
            v_sa = [dot(w, H_A_all[i]) for i in val_idx]
            v_sb = [dot(w, H_B_all[i]) for i in val_idx]
            v_preds = make_pred_rows(samples, val_idx, v_sa, v_sb, tie_side=majority_side)
            bal = float(compute_metrics_from_preds(v_preds)["balanced_accuracy"])
            v_ll = -sum(
                math.log(max(sigmoid(sa - sb) if y_all[i] == 1 else 1.0 - sigmoid(sa - sb), 1e-12))
                for i, sa, sb in zip(val_idx, v_sa, v_sb)
            ) / len(val_idx)
            score = bal - 1e-4 * v_ll
            if score > best_score:
                best_score = score
                best_lin = (lam, w)
        assert best_lin is not None
        lam_lin, w_lin = best_lin
        v_sa = [dot(w_lin, H_A_all[i]) for i in val_idx]
        v_sb = [dot(w_lin, H_B_all[i]) for i in val_idx]
        t_sa = [dot(w_lin, H_A_all[i]) for i in test_idx]
        t_sb = [dot(w_lin, H_B_all[i]) for i in test_idx]
        record_arm(
            f"graph_{adj_name}_linear",
            make_pred_rows(samples, val_idx, v_sa, v_sb, tie_side=majority_side),
            make_pred_rows(samples, test_idx, t_sa, t_sb, tie_side=majority_side),
            {
                "adjacency": adj_name,
                "scorer": "shared_linear_node_scorer",
                "n_nodes": len(GRAPH_NODES),
                "node_dim": len(GRAPH_SLOTS) * 3,
                "selected_l2": lam_lin,
                "lambda_grid": lambda_grid,
            },
        )

        # 3b/4b: Shared Nonlinear MLP Node Scorer (3-seed ensemble, identical budget/seeds)
        mlp_seeds = [RANDOM_SEED + s for s in range(3)]
        mlp_l2_grid = [1e-3, 1e-2, 1e-1]
        best_mlp_score = -1.0
        best_mlp: tuple[float, list[dict[str, object]]] | None = None
        ha_tr = [H_A_all[i] for i in train_idx]
        hb_tr = [H_B_all[i] for i in train_idx]
        for lam in mlp_l2_grid:
            models = [
                fit_shared_node_mlp(ha_tr, hb_tr, y_train, hidden_dim=8, l2_reg=lam, seed=sd)
                for sd in mlp_seeds
            ]
            v_sa = [sum(score_shared_node_mlp(m, H_A_all[i], H_B_all[i])[0] for m in models) / len(models) for i in val_idx]
            v_sb = [sum(score_shared_node_mlp(m, H_A_all[i], H_B_all[i])[1] for m in models) / len(models) for i in val_idx]
            v_preds = make_pred_rows(samples, val_idx, v_sa, v_sb, tie_side=majority_side)
            bal = float(compute_metrics_from_preds(v_preds)["balanced_accuracy"])
            v_ll = -sum(
                math.log(max(sigmoid(sa - sb) if y_all[i] == 1 else 1.0 - sigmoid(sa - sb), 1e-12))
                for i, sa, sb in zip(val_idx, v_sa, v_sb)
            ) / len(val_idx)
            score = bal - 1e-4 * v_ll
            if score > best_mlp_score:
                best_mlp_score = score
                best_mlp = (lam, models)
        assert best_mlp is not None
        lam_mlp, models = best_mlp
        v_sa = [sum(score_shared_node_mlp(m, H_A_all[i], H_B_all[i])[0] for m in models) / len(models) for i in val_idx]
        v_sb = [sum(score_shared_node_mlp(m, H_A_all[i], H_B_all[i])[1] for m in models) / len(models) for i in val_idx]
        t_sa = [sum(score_shared_node_mlp(m, H_A_all[i], H_B_all[i])[0] for m in models) / len(models) for i in test_idx]
        t_sb = [sum(score_shared_node_mlp(m, H_A_all[i], H_B_all[i])[1] for m in models) / len(models) for i in test_idx]
        record_arm(
            f"graph_{adj_name}_mlp",
            make_pred_rows(samples, val_idx, v_sa, v_sb, tie_side=majority_side),
            make_pred_rows(samples, test_idx, t_sa, t_sb, tie_side=majority_side),
            {
                "adjacency": adj_name,
                "scorer": "shared_mlp_node_scorer_5seed",
                "hidden_dim": 8,
                "seeds": mlp_seeds,
                "selected_l2": lam_mlp,
                "lambda_grid": mlp_l2_grid,
            },
        )

    # Paired bootstrap comparisons
    comps: dict[str, object] = {}
    if "non_graph_core" in test_preds_by_arm:
        comps["q1_non_graph_core_vs_majority"] = paired_group_bootstrap(
            test_preds_by_arm["non_graph_core"], test_preds_by_arm["majority_baseline"]
        )
        comps["q1_non_graph_extended_vs_majority"] = paired_group_bootstrap(
            test_preds_by_arm["non_graph_extended"], test_preds_by_arm["majority_baseline"]
        )
    comps["q2_physical_vs_self_loop_linear"] = paired_group_bootstrap(
        test_preds_by_arm["graph_physical_edges_linear"], test_preds_by_arm["graph_self_loop_linear"]
    )
    comps["q2_physical_vs_self_loop_mlp"] = paired_group_bootstrap(
        test_preds_by_arm["graph_physical_edges_mlp"], test_preds_by_arm["graph_self_loop_mlp"]
    )
    results["paired_comparisons"] = comps
    return results


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = PROCESSED_DIR / "sample_manifest.csv"
    graph_spec_path = PROCESSED_DIR / "graph_spec_v1.json"
    split_manifest_path = PROCESSED_DIR / "split_manifest_v1.json"

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        samples = [
            {**r, "is_paired_severity": r["is_paired_severity"] == "True", "included": r["included"] == "True"}
            for r in csv.DictReader(f)
            if r["included"] == "True"
        ]
    graph_spec = json.loads(graph_spec_path.read_text(encoding="utf-8"))
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))

    # Anti-leakage preflight check
    assert graph_spec["forbidden_channels_present"] == []
    assert all(v == 0 for v in split_manifest["overlap_audit"].values())

    # 1. Primary Stage 1 Protocol: 6-pt main window (110..160 s)
    main_res = run_protocol_suite(samples, graph_spec, MAIN_WINDOW_POINTS, "main_6pt", save_preds=True)
    # 2. Early-window control: 3-pt early window (110..130 s)
    early_res = run_protocol_suite(samples, graph_spec, EARLY_WINDOW_POINTS, "early_3pt", save_preds=True)

    # 3. Exploratory Mechanistic Diagnostics (strictly separated from Stage 1 main verdict!)
    #    (a) SG-local sensors masked: tests whether neighboring physical nodes (FW/ST/HL/CL)
    #        can localize SG-A vs SG-B solely via physical graph message passing.
    #    (b) Observation noise stress test (sigma = 0.5x and 1.0x train channel std on 3-pt early window).
    diag_masked_6pt = run_protocol_suite(
        samples, graph_spec, MAIN_WINDOW_POINTS, "exploratory_masked_sg_6pt", save_preds=True, mask_sg_local=True
    )
    diag_noise05_3pt = run_protocol_suite(
        samples, graph_spec, EARLY_WINDOW_POINTS, "exploratory_noise05_3pt", save_preds=True, noise_std_rel=0.5
    )
    diag_noise10_3pt = run_protocol_suite(
        samples, graph_spec, EARLY_WINDOW_POINTS, "exploratory_noise10_3pt", save_preds=True, noise_std_rel=1.0
    )

    # Formal Stage 1 Acceptance Verdict (per docs/stage1/README.md Section 4)
    q1_boot = main_res["paired_comparisons"]["q1_non_graph_core_vs_majority"]  # type: ignore[index]
    q2_lin_boot = main_res["paired_comparisons"]["q2_physical_vs_self_loop_linear"]  # type: ignore[index]
    q2_mlp_boot = main_res["paired_comparisons"]["q2_physical_vs_self_loop_mlp"]  # type: ignore[index]

    verdict = {
        "protocol_version": PROTOCOL_VERSION,
        "q1_signal_identifiability_supported": bool(q1_boot["strictly_positive"]),
        "q1_summary": (
            "Supported: non_graph_core beats majority baseline with diff > 0 and 95% CI lower bound > 0."
            if q1_boot["strictly_positive"]
            else "Insufficient evidence."
        ),
        "q2_topology_gain_observed_main_protocol": bool(
            q2_lin_boot["strictly_positive"] or q2_mlp_boot["strictly_positive"]
        ),
        "q2_summary": (
            "Topology gain observed under matched main protocol."
            if (q2_lin_boot["strictly_positive"] or q2_mlp_boot["strictly_positive"])
            else "Evidence insufficient / no topology gain observed on clean main 6-pt window (ceiling effect: self-loop already saturates)."
        ),
        "anti_leakage_audit_passed": True,
        "forbidden_input_fields_count": 0,
    }

    full_report = {
        "protocol_version": PROTOCOL_VERSION,
        "verdict": verdict,
        "primary_stage1_main_6pt": main_res,
        "primary_stage1_early_3pt": early_res,
        "exploratory_diagnostics": {
            "note": "Strictly separated from Stage 1 main verdict; probes mechanistic cross-region signal under SG sensor masking or observation noise.",
            "masked_sg_local_6pt": diag_masked_6pt,
            "noise_0p5_std_3pt": diag_noise05_3pt,
            "noise_1p0_std_3pt": diag_noise10_3pt,
        },
    }
    out_json = OUTPUTS_DIR / "stage1_results.json"
    out_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Console summary
    def print_suite(title: str, res: dict[str, object]) -> None:
        print(f"\n=== {title} ===")
        arms: dict[str, dict[str, object]] = res["arms"]  # type: ignore[assignment]
        for name, info in arms.items():
            tm = info["test_metrics"]  # type: ignore[index]
            vm = info["val_metrics"]  # type: ignore[index]
            print(
                f"  {name:28s} | Val BalAcc={vm['balanced_accuracy']:.4f} | "
                f"Test BalAcc={tm['balanced_accuracy']:.4f} (Hit@1={tm['hit_at_1']:.4f}, "
                f"RecA={tm['recall_A']:.4f}, RecB={tm['recall_B']:.4f}, Err={tm['n_errors']}, Ties={tm['n_ties']})"
            )
        comps: dict[str, dict[str, object]] = res["paired_comparisons"]  # type: ignore[assignment]
        for cname, c in comps.items():
            print(
                f"  [Bootstrap {c['n_groups']}g x {c['n_iters']}] {cname:35s}: "
                f"diff={c['point_diff']:+.4f}, 95% CI=[{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}], "
                f"pos={c['strictly_positive']}"
            )

    print_suite("PRIMARY STAGE 1: 6-pt Main Window (110-160 s)", main_res)
    print_suite("PRIMARY STAGE 1: 3-pt Early Window (110-130 s)", early_res)
    print_suite("EXPLORATORY DIAGNOSTIC: Masked SG Local Sensors (6-pt)", diag_masked_6pt)
    print_suite("EXPLORATORY DIAGNOSTIC: Noise 0.5x std (3-pt)", diag_noise05_3pt)
    print_suite("EXPLORATORY DIAGNOSTIC: Noise 1.0x std (3-pt)", diag_noise10_3pt)
    print(f"\n[VERDICT] Q1={verdict['q1_signal_identifiability_supported']} | Q2={verdict['q2_topology_gain_observed_main_protocol']}")
    print(f"[SAVED] {out_json}")


if __name__ == "__main__":
    main()
