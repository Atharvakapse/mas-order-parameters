"""
evaluate_early_warning.py — Online Early-Warning Benchmark with Non-Tipping
Null Controls and Time-Clock Baseline.

1. Generates 8 non-tipping null trajectories (beta_learn: 0 -> 0.9, seeds 500..507)
   logged to results/learning_agents/ramp_null_raw.csv.
2. Evaluates causal (zero look-ahead) ROC-AUC on:
   - Tipping + Non-Tipping Null pool (defeats monotonic time-clock confound)
   - Hard-negative pre-tipping windows (tau in [-H-600, -H) vs [-H, 0))
   explicitly including the naive Time Clock (t) baseline.
3. Evaluates LOSO 5%-FPR sustained alarm detection, lead time, and null FPR.
4. Saves early_warning_benchmark.json, aligned_summary.csv, and
   fig5_early_warning_benchmark.png.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.learning_model import AdaptiveMarketModel
from src.metrics import compute_acf_lag, surrogate_te_test

RAW_PATH = os.path.join(PROJECT_ROOT, "results", "learning_agents", "ramp_raw.csv")
NULL_PATH = os.path.join(PROJECT_ROOT, "results", "learning_agents", "ramp_null_raw.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "learning_agents")


def _run_null_ramp_trial(seed: int) -> pd.DataFrame:
    """Run a non-tipping subcritical null ramp (beta_learn: 0.0 -> 0.9)."""
    n_steps = 4000
    beta_max = 0.9
    window = 300
    stride = 40

    model = AdaptiveMarketModel(
        n_noise=60,
        n_momentum=25,
        n_market_maker=15,
        j_herd=4.0,
        beta_learn=0.0,
        learning_rate=0.05,
        reward_scale=100.0,
        herding_cost=0.0,
        avg_degree=8.0,
        price_impact=0.005,
        seed=seed,
    )

    beta_schedule = np.linspace(0.0, beta_max, n_steps)
    for t in range(n_steps):
        model.beta_learn = float(beta_schedule[t])
        model.step()

    actions = model.get_agent_actions_array()
    herd_hist = np.array(model.herding_fraction_history)
    eff_j_hist = np.array(model.effective_j_history)
    m_series = np.mean(actions, axis=0)

    rng = np.random.default_rng(seed)
    edge_idx = rng.choice(len(model.edge_list), size=min(30, len(model.edge_list)), replace=False)
    sample_edges = model.edge_list[edge_idx]

    records = []
    for end in range(window, n_steps + 1, stride):
        start = end - window
        m_win = m_series[start:end]
        a_win = actions[:, start:end]

        te_exc = []
        for i, j in sample_edges:
            res = surrogate_te_test(
                a_win[int(i)],
                a_win[int(j)],
                estimator="discrete",
                n_surrogates=6,
                seed=int(rng.integers(0, 2**31)),
                k=1,
                l=1,
                delay=1,
            )
            te_exc.append(res["te_excess"])

        records.append(
            {
                "t": end,
                "seed": seed,
                "beta_learn": float(beta_schedule[end - 1]),
                "herding_fraction": float(np.mean(herd_hist[start:end])),
                "effective_J": float(np.mean(eff_j_hist[start:end])),
                "m_abs_mean": float(np.mean(np.abs(m_win))),
                "susceptibility": float(model.n_total * np.var(m_win)),
                "m_acf1": compute_acf_lag(m_win, lag=1),
                "te_edge_excess": float(np.mean(te_exc)),
            }
        )

    return pd.DataFrame(records)


def compute_roc_curve_and_auc(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact ROC curve and AUC via rank statistics."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    ranks = rankdata(scores, method="average")
    auc = (np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    return fpr, tpr, float(auc)


def _add_causal_z_scores(df_in: pd.DataFrame) -> pd.DataFrame:
    """Add causal z-scores normalized strictly against each trajectory's t <= 1100 baseline."""
    chunks = []
    for _, g in df_in.groupby("seed"):
        g = g.sort_values("t").copy()
        base = g[g["t"] <= 1100]
        for col in ["te_edge_excess", "susceptibility", "m_acf1", "m_abs_mean"]:
            mu = float(base[col].mean())
            sd = max(float(base[col].std(ddof=1)), 1e-8)
            g[f"{col}_z"] = (g[col] - mu) / sd
        g["composite_ews_z"] = (
            g["te_edge_excess_z"] + g["m_acf1_z"] + g["susceptibility_z"]
        ) / 3.0
        chunks.append(g)
    return pd.concat(chunks, ignore_index=True)


def main() -> None:
    # 1. Generate non-tipping null trajectories if not already saved
    null_seeds = list(range(500, 508))
    if not os.path.exists(NULL_PATH):
        print(f"Generating {len(null_seeds)} non-tipping null ramp trajectories (beta_learn: 0 -> 0.9)...", flush=True)
        t0 = time.time()
        max_workers = min(6, max(1, (os.cpu_count() or 2) - 2))
        null_dfs = []
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for fut in as_completed([pool.submit(_run_null_ramp_trial, s) for s in null_seeds]):
                null_dfs.append(fut.result())
        df_null_raw = pd.concat(null_dfs, ignore_index=True).sort_values(["t", "seed"]).reset_index(drop=True)
        df_null_raw.to_csv(NULL_PATH, index=False)
        print(f"Saved {NULL_PATH} in {time.time() - t0:.1f}s.", flush=True)
    else:
        df_null_raw = pd.read_csv(NULL_PATH)

    null_tipped = int(sum(g["m_abs_mean"].max() >= 0.50 for _, g in df_null_raw.groupby("seed")))
    print(f"Null control check: {null_tipped}/{len(null_seeds)} null trajectories crossed <|m|>=0.50 "
          f"(max <|m|>={df_null_raw['m_abs_mean'].max():.3f}).", flush=True)

    # 2. Load tipping trajectories and align to t_lock
    df_tip_raw = pd.read_csv(RAW_PATH).sort_values(["seed", "t"]).reset_index(drop=True)
    df_tip = _add_causal_z_scores(df_tip_raw)
    df_null = _add_causal_z_scores(df_null_raw)
    df_null["is_tipping_run"] = 0
    df_null["tau"] = np.nan

    lock_times = {}
    aligned_chunks = []
    for seed, g in df_tip.groupby("seed"):
        g = g.sort_values("t").copy()
        hits = g.loc[g["m_abs_mean"] >= 0.50, "t"]
        t_lock = int(hits.iloc[0]) if len(hits) > 0 else int(g["t"].max())
        lock_times[int(seed)] = t_lock
        g["tau"] = g["t"] - t_lock
        g["is_tipping_run"] = 1
        aligned_chunks.append(g)
    df_tip = pd.concat(aligned_chunks, ignore_index=True)

    # Event-aligned summary
    sub_aligned = df_tip[(df_tip["tau"] >= -1800) & (df_tip["tau"] <= 400)]
    cols = ["te_edge_excess", "susceptibility", "m_acf1", "m_abs_mean", "herding_fraction", "composite_ews_z"]
    grp = sub_aligned.groupby("tau")[cols]
    counts = grp.size().rename("n_seeds")
    aligned_summary = pd.concat(
        [
            counts,
            grp.mean().add_suffix("_mean"),
            grp.std(ddof=1).add_suffix("_std"),
            (grp.std(ddof=1).div(np.sqrt(counts), axis=0)).add_suffix("_sem"),
        ],
        axis=1,
    ).reset_index()
    aligned_summary = aligned_summary[aligned_summary["n_seeds"] >= 4].reset_index(drop=True)
    aligned_summary.to_csv(os.path.join(OUT_DIR, "aligned_summary.csv"), index=False)

    # 3. ROC-AUC Benchmarks (with Time Clock t baseline!)
    indicators = {
        "composite_ews_z": "Composite (ΔTE + χ + ACF1)",
        "te_edge_excess_z": "Rolling Edge ΔTE (z)",
        "susceptibility_z": "Rolling Susceptibility χ (z)",
        "m_acf1_z": "Rolling Order ACF(1) (z)",
        "m_abs_mean_z": "Baseline <|m|> (z)",
        "t": "Naive Time Clock (t)",
    }

    pre_tip = df_tip[df_tip["tau"] < 0].copy()
    pooled_with_null = pd.concat([pre_tip, df_null], ignore_index=True)
    horizons = [200, 300, 400]

    roc_with_null = {}
    roc_hard_neg = {}

    print("\n" + "=" * 92)
    print("BENCHMARK A: TIPPING + NON-TIPPING NULL ROC-AUC (defeats monotonic time-clock confound)")
    print("=" * 92)
    for h in horizons:
        y = ((pooled_with_null["is_tipping_run"] == 1) & (pooled_with_null["tau"] >= -h)).astype(int).to_numpy()
        roc_with_null[str(h)] = {}
        parts = [f"H={h:3d} (pos={int(y.sum())}/{len(y)}):"]
        for key, label in indicators.items():
            _, _, auc = compute_roc_curve_and_auc(y, pooled_with_null[key].to_numpy())
            roc_with_null[str(h)][key] = {"label": label, "auc": round(auc, 4)}
            parts.append(f"{key}={auc:.3f}")
        print("  " + " | ".join(parts), flush=True)

    print("\n" + "=" * 92)
    print("BENCHMARK B: HARD-NEGATIVE ROC-AUC (tipping runs only: tau in [-H-600, -H) vs [-H, 0))")
    print("=" * 92)
    for h in horizons:
        sub = pre_tip[pre_tip["tau"] >= -h - 600]
        y = (sub["tau"] >= -h).astype(int).to_numpy()
        roc_hard_neg[str(h)] = {}
        parts = [f"H={h:3d} (pos={int(y.sum())}/{len(y)}):"]
        for key, label in indicators.items():
            _, _, auc = compute_roc_curve_and_auc(y, sub[key].to_numpy())
            roc_hard_neg[str(h)][key] = {"label": label, "auc": round(auc, 4)}
            parts.append(f"{key}={auc:.3f}")
        print("  " + " | ".join(parts), flush=True)

    # 4. LOSO 5%-FPR Online Lead-Time & Null-Trajectory Specificity
    # Threshold calibrated strictly on calm windows (tau < -600 of 7 train tipping + all t > 1100 of 7 train null)
    target_fpr = 0.05
    tip_seeds = sorted(lock_times.keys())
    null_seed_list = sorted(df_null["seed"].unique())
    lead_results = {}

    print("\n" + "=" * 92)
    print("ONLINE LEAD-TIME & NULL SPECIFICITY (LOSO 5%-FPR threshold, 2 consecutive alarm windows)")
    print("=" * 92)
    for key, label in indicators.items():
        if key == "t":
            continue
        leads = []
        tip_detected = 0
        null_traj_fp = 0
        null_win_fp = 0
        null_win_total = 0

        for idx_fold in range(len(tip_seeds)):
            test_tip_seed = tip_seeds[idx_fold]
            test_null_seed = null_seed_list[idx_fold]

            train_calm_tip = df_tip[
                (df_tip["seed"] != test_tip_seed) & (df_tip["tau"] < -600) & (df_tip["t"] > 1100)
            ][key].to_numpy()
            train_calm_null = df_null[
                (df_null["seed"] != test_null_seed) & (df_null["t"] > 1100)
            ][key].to_numpy()
            thresh = float(np.quantile(np.concatenate([train_calm_tip, train_calm_null]), 1.0 - target_fpr))

            # Evaluate held-out tipping trajectory
            g_tip = df_tip[(df_tip["seed"] == test_tip_seed) & (df_tip["t"] > 1100) & (df_tip["t"] <= lock_times[test_tip_seed])].sort_values("t")
            vals = g_tip[key].to_numpy()
            ts = g_tip["t"].to_numpy()
            alarm_t = None
            for i in range(1, len(vals)):
                if vals[i - 1] >= thresh and vals[i] >= thresh:
                    alarm_t = int(ts[i])
                    break
            if alarm_t is not None and alarm_t < lock_times[test_tip_seed]:
                tip_detected += 1
                leads.append(lock_times[test_tip_seed] - alarm_t)

            # Evaluate held-out non-tipping null trajectory
            g_null = df_null[(df_null["seed"] == test_null_seed) & (df_null["t"] > 1100)].sort_values("t")
            nvals = g_null[key].to_numpy()
            null_win_total += len(nvals)
            null_win_fp += int((nvals >= thresh).sum())
            fired_null = any(nvals[i - 1] >= thresh and nvals[i] >= thresh for i in range(1, len(nvals)))
            if fired_null:
                null_traj_fp += 1

        null_win_fpr = null_win_fp / max(null_win_total, 1)
        lead_results[key] = {
            "label": label,
            "tip_detection_rate": round(tip_detected / len(tip_seeds), 4),
            "tip_detected_count": tip_detected,
            "lead_time_mean": round(float(np.mean(leads)), 1) if leads else 0.0,
            "lead_time_std": round(float(np.std(leads, ddof=1)), 1) if len(leads) > 1 else 0.0,
            "lead_times": leads,
            "null_window_fpr": round(null_win_fpr, 4),
            "null_trajectory_fp_count": null_traj_fp,
        }
        print(
            f"  {label:30s} | Tip Det={tip_detected}/8 | "
            f"Lead={lead_results[key]['lead_time_mean']:5.1f}±{lead_results[key]['lead_time_std']:5.1f} | "
            f"Null Win FPR={null_win_fpr:.3f} | Null Traj FP={null_traj_fp}/8",
            flush=True,
        )

    out_json = {
        "null_trajectories_tipped": null_tipped,
        "lock_times_by_seed": lock_times,
        "roc_auc_with_null_controls": roc_with_null,
        "roc_auc_hard_negatives": roc_hard_neg,
        "online_lead_time_loso_fpr05": lead_results,
    }
    with open(os.path.join(OUT_DIR, "early_warning_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # 5. Plot updated Figure 5
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    fig.suptitle(
        "Online Early-Warning Evaluation: Tipping vs. Non-Tipping Null Q-Learning Ramps (8 + 8 seeds)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: Event-aligned tipping vs null baseline band
    ax = axes[0]
    taus = aligned_summary["tau"].to_numpy()
    ax2 = ax.twinx()

    m1 = aligned_summary["te_edge_excess_mean"].to_numpy()
    c1 = 1.96 * aligned_summary["te_edge_excess_sem"].to_numpy()
    l1, = ax.plot(taus, m1, color="seagreen", linewidth=2.0, label="Tipping Edge ΔTE (left)")
    ax.fill_between(taus, m1 - c1, m1 + c1, color="seagreen", alpha=0.18)

    null_te_mean = float(df_null["te_edge_excess"].mean())
    null_te_sd = float(df_null["te_edge_excess"].std())
    l_null = ax.axhline(null_te_mean, color="seagreen", linestyle=":", linewidth=1.3,
                        label=f"Null Mean ΔTE ({null_te_mean:.3f})")
    ax.axhspan(null_te_mean - null_te_sd, null_te_mean + null_te_sd, color="seagreen", alpha=0.07)

    m2 = aligned_summary["susceptibility_mean"].to_numpy()
    c2 = 1.96 * aligned_summary["susceptibility_sem"].to_numpy()
    l2, = ax2.plot(taus, m2, color="purple", linestyle="--", linewidth=2.0, label="Tipping χ (right)")
    ax2.fill_between(taus, m2 - c2, m2 + c2, color="purple", alpha=0.14)

    ax.axvline(0, color="black", linestyle=":", linewidth=1.2)
    ax.set_title("A. Event-Aligned Precursors vs. Null Band")
    ax.set_xlabel("Steps relative to tipping onset (τ = t − t_lock)")
    ax.set_ylabel("Edge ΔTE (nats)", color="seagreen")
    ax2.set_ylabel("Susceptibility χ", color="purple")
    ax.legend(handles=[l1, l_null, l2], loc="upper left", fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel B: ROC Curves (Tipping + Null pool, H=300) including Time Clock t
    ax = axes[1]
    y_300 = ((pooled_with_null["is_tipping_run"] == 1) & (pooled_with_null["tau"] >= -300)).astype(int).to_numpy()
    roc_styles = [
        ("composite_ews_z", "crimson", "-"),
        ("te_edge_excess_z", "seagreen", "-"),
        ("susceptibility_z", "purple", "--"),
        ("m_acf1_z", "darkorange", "-."),
        ("m_abs_mean_z", "gray", ":"),
        ("t", "black", (0, (3, 3))),
    ]
    for key, col, ls in roc_styles:
        fpr, tpr, auc = compute_roc_curve_and_auc(y_300, pooled_with_null[key].to_numpy())
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=1.8,
                label=f"{indicators[key]} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.25, linewidth=1.0)
    ax.set_title("B. ROC: Tipping vs. Null Controls (H = 300)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=7.2)
    ax.grid(alpha=0.25)

    # Panel C: LOSO Lead-Time Bar Plot annotated with Null Window FPR
    ax = axes[2]
    keys_order = ["composite_ews_z", "te_edge_excess_z", "susceptibility_z", "m_acf1_z", "m_abs_mean_z"]
    labels_short = ["Composite\n(ΔTE+χ+ACF)", "Edge\nΔTE", "Suscept.\nχ", "Order\nACF(1)", "Baseline\n<|m|>"]
    cols_bar = ["crimson", "seagreen", "purple", "darkorange", "gray"]
    means = [lead_results[k]["lead_time_mean"] for k in keys_order]
    stds = [lead_results[k]["lead_time_std"] for k in keys_order]
    x_pos = np.arange(len(keys_order))
    bars = ax.bar(x_pos, means, yerr=stds, capsize=4, color=cols_bar, alpha=0.85)
    for bar, k in zip(bars, keys_order):
        fpr_txt = f"FPR={lead_results[k]['null_window_fpr']:.2f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, 20, fpr_txt,
                ha="center", va="bottom", fontsize=7.0, color="white", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_short, fontsize=8.2)
    ax.set_ylabel("Lead Time before t_lock (steps)")
    ax.set_title("C. LOSO Lead Time (5% Calm FPR) & Null FPR")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig5_early_warning_benchmark.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"\nUpdated Figure 5 and benchmark JSON saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
