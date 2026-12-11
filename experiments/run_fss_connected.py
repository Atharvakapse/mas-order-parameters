"""
run_fss_connected.py — Fast Finite-Size Scaling audit & upgrade for both
Baseline Mixed (60/25/15) and Pure Noise (100/0/0) regimes across
N in {50, 100, 250, 500} (12 seeds each).

Fixes Audit Issues 3 and 5:
  - Computes connected susceptibility chi_conn = N * Var(|m|) alongside chi = N * Var(m)
  - Demonstrates textbook Binder cumulant U_4 -> 0 crossing in Pure Noise
    contrasted with global price-feedback leptokurtosis (U_4 < 0) in Baseline Mixed
  - Removes invalid lag-truncated tau_int power-law fit from Figure 2

Saves results under results/finite_size_scaling_v2/ and updates
results/finite_size_scaling/fig2_finite_size_scaling.png.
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.metrics import compute_acf_lag, surrogate_te_test
from src.model import MarketModel


SIZE_CONFIGS_MIXED = {
    50: (30, 12, 8),
    100: (60, 25, 15),
    250: (150, 62, 38),
    500: (300, 125, 75),
}


def _run_fast_trial(task: dict) -> dict:
    regime = str(task["regime"])
    n_total = int(task["N"])
    j_val = float(task["J"])
    seed = int(task["seed"])

    if regime == "baseline":
        n_noise, n_mom, n_mm = SIZE_CONFIGS_MIXED[n_total]
    else:
        n_noise, n_mom, n_mm = n_total, 0, 0

    model = MarketModel(
        n_noise=n_noise,
        n_momentum=n_mom,
        n_market_maker=n_mm,
        herding=j_val,
        mode="kinetic",
        avg_degree=8.0,
        price_impact=0.005,
        seed=seed,
    )

    n_steps = int(task["n_steps"])
    burn_in = int(task["burn_in"])
    for _ in range(n_steps):
        model.step()

    actions = model.get_agent_actions_array()[:, burn_in:]
    m = np.mean(actions, axis=0)
    m_abs = np.abs(m)
    m2 = float(np.mean(m**2))
    m4 = float(np.mean(m**4))
    binder_u4 = float(1.0 - m4 / (3.0 * m2 * m2)) if m2 > 1e-12 else 0.0

    # Fast exact discrete edge Delta-TE
    rng = np.random.default_rng(seed)
    edges = model.edge_list
    e_idx = rng.choice(len(edges), size=min(30, len(edges)), replace=False)
    te_exc = []
    for i, j in edges[e_idx]:
        res = surrogate_te_test(
            actions[int(i)],
            actions[int(j)],
            estimator="discrete",
            n_surrogates=6,
            seed=int(rng.integers(0, 2**31)),
            k=1,
            l=1,
            delay=1,
        )
        te_exc.append(res["te_excess"])

    return {
        "regime": regime,
        "N": n_total,
        "J": j_val,
        "seed": seed,
        "m_abs_mean": float(np.mean(m_abs)),
        "susceptibility": float(n_total * np.var(m)),
        "susceptibility_conn": float(n_total * np.var(m_abs)),
        "binder_u4": binder_u4,
        "m_acf1": compute_acf_lag(m, lag=1),
        "te_edge_excess": float(np.mean(te_exc)),
    }


def _find_crossings(sub_df: pd.DataFrame, j_min: float) -> dict:
    sizes = sorted(sub_df["N"].unique())
    crossings = {}
    for n1, n2 in zip(sizes[:-1], sizes[1:]):
        d1 = sub_df[sub_df["N"] == n1].sort_values("J")
        d2 = sub_df[sub_df["N"] == n2].sort_values("J")
        js = d1["J"].to_numpy()
        diff = d1["binder_u4_mean"].to_numpy() - d2["binder_u4_mean"].to_numpy()
        cands = []
        for i in range(len(js) - 1):
            if js[i] < j_min:
                continue
            if diff[i] == 0.0:
                cands.append(float(js[i]))
            elif diff[i] * diff[i + 1] < 0:
                frac = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
                cands.append(round(float(js[i] + frac * (js[i + 1] - js[i])), 4))
        crossings[f"{int(n1)}_vs_{int(n2)}"] = cands
    return crossings


def _analyze_regime(summary_df: pd.DataFrame, regime: str, j_min_cross: float) -> dict:
    sub_r = summary_df[summary_df["regime"] == regime]
    sizes = sorted(sub_r["N"].unique())
    chi_max, chi_conn_max = [], []
    peaks = {}
    for n_val in sizes:
        sub = sub_r[sub_r["N"] == n_val].sort_values("J")
        i_chi = int(np.argmax(sub["susceptibility_mean"].to_numpy()))
        i_conn = int(np.argmax(sub["susceptibility_conn_mean"].to_numpy()))
        i_te = int(np.argmax(sub["te_edge_excess_mean"].to_numpy()))
        c_val = float(sub["susceptibility_mean"].iloc[i_chi])
        cc_val = float(sub["susceptibility_conn_mean"].iloc[i_conn])
        chi_max.append(c_val)
        chi_conn_max.append(cc_val)
        peaks[int(n_val)] = {
            "J_peak_chi": float(sub["J"].iloc[i_chi]),
            "chi_max": round(c_val, 3),
            "J_peak_chi_conn": float(sub["J"].iloc[i_conn]),
            "chi_conn_max": round(cc_val, 3),
            "J_peak_te_edge": float(sub["J"].iloc[i_te]),
            "te_edge_max": round(float(sub["te_edge_excess_mean"].iloc[i_te]), 4),
            "binder_u4_min_J": round(float(sub["binder_u4_mean"].iloc[0]), 4),
        }

    log_n = np.log(np.array(sizes, dtype=np.float64))
    exp_chi, _ = np.polyfit(log_n, np.log(np.array(chi_max)), 1)
    exp_conn, _ = np.polyfit(log_n, np.log(np.array(chi_conn_max)), 1)
    return {
        "per_size_peaks": peaks,
        "chi_max_exponent": round(float(exp_chi), 3),
        "chi_conn_max_exponent": round(float(exp_conn), 3),
        "binder_crossings": _find_crossings(sub_r, j_min=j_min_cross),
    }


def make_figure(summary_df: pd.DataFrame, analysis: dict, out_paths: list[str]) -> None:
    sizes = [50, 100, 250, 500]
    colors = {50: "#1f77b4", 100: "#ff7f0e", 250: "#2ca02c", 500: "#d62728"}

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    fig.suptitle(
        "Finite-Size Scaling: Pure-Noise Ising Benchmark vs. Heterogeneous Market (12 seeds, 95% CI)",
        fontsize=13.5,
        fontweight="bold",
    )

    def plot_curve(ax, regime, col, title, ylabel, hline0=False):
        sub_r = summary_df[summary_df["regime"] == regime]
        for n_val in sizes:
            sub = sub_r[sub_r["N"] == n_val].sort_values("J")
            js = sub["J"].to_numpy()
            mean = sub[f"{col}_mean"].to_numpy()
            ci = 1.96 * sub[f"{col}_sem"].to_numpy()
            ax.plot(js, mean, marker="o", markersize=3.5, linewidth=1.8, color=colors[n_val], label=f"N={n_val}")
            ax.fill_between(js, mean - ci, mean + ci, color=colors[n_val], alpha=0.14)
        if hline0:
            ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Social Coupling J")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    plot_curve(axes[0, 0], "pure_noise", "binder_u4", "A. Pure Noise: Binder Cumulant U₄ (U₄ → 0)", "U₄", hline0=True)
    plot_curve(axes[0, 1], "pure_noise", "susceptibility_conn", "B. Pure Noise: Connected χ_conn = N·Var(|m|)", "χ_conn")
    plot_curve(axes[0, 2], "pure_noise", "te_edge_excess", "C. Pure Noise: Edge ΔTE (neighbor j → i)", "Excess TE (nats)")

    plot_curve(axes[1, 0], "baseline", "binder_u4", "D. Baseline Mixed: Binder U₄ (leptokurtic U₄ < 0)", "U₄", hline0=True)
    plot_curve(axes[1, 1], "baseline", "susceptibility_conn", "E. Baseline Mixed: Connected χ_conn = N·Var(|m|)", "χ_conn")

    # Panel F: Log-log scaling of chi and chi_conn for both regimes
    ax = axes[1, 2]
    n_arr = np.array(sizes, dtype=np.float64)
    for reg, label_pfx, col, mk in [
        ("baseline", "Baseline", "purple", "o"),
        ("pure_noise", "Pure Noise", "teal", "s"),
    ]:
        p = analysis[reg]["per_size_peaks"]
        chi_vals = [p[n]["chi_max"] for n in sizes]
        conn_vals = [p[n]["chi_conn_max"] for n in sizes]
        ax.loglog(n_arr, chi_vals, f"{mk}-", color=col, linewidth=2.0,
                  label=f"{label_pfx} χ ~ N^{analysis[reg]['chi_max_exponent']:.2f}")
        ax.loglog(n_arr, conn_vals, f"{mk}--", color=col, linewidth=1.8, alpha=0.75,
                  label=f"{label_pfx} χ_conn ~ N^{analysis[reg]['chi_conn_max_exponent']:.2f}")

    ax.set_title("F. Power-Law Scaling of χ and χ_conn (log-log)")
    ax.set_xlabel("System Size N")
    ax.set_ylabel("Peak Susceptibility")
    ax.legend(fontsize=7.5)
    ax.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    for p in out_paths:
        plt.savefig(p, dpi=300)
    plt.close()


def main() -> None:
    out_dir = os.path.join(PROJECT_ROOT, "results", "finite_size_scaling_v2")
    os.makedirs(out_dir, exist_ok=True)

    grids = {
        "pure_noise": [1.0, 1.3, 1.5, 1.65, 1.75, 1.85, 1.95, 2.05, 2.2, 2.4, 2.7],
        "baseline": [1.5, 2.0, 2.3, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.15, 3.3, 3.6],
    }
    sizes = [50, 100, 250, 500]
    seeds = list(range(600, 612))  # 12 seeds
    max_workers = min(6, max(1, (os.cpu_count() or 2) - 2))

    tasks = []
    for regime, j_grid in grids.items():
        for n_val in sizes:
            for j_val in j_grid:
                for seed in seeds:
                    tasks.append({
                        "regime": regime,
                        "N": n_val,
                        "J": j_val,
                        "seed": seed,
                        "n_steps": 2500,
                        "burn_in": 400,
                    })

    print(f"Launching Connected-Chi & Pure-Noise FSS ({len(tasks)} runs on {max_workers} workers)...", flush=True)
    t0 = time.time()
    rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fut in as_completed([pool.submit(_run_fast_trial, t) for t in tasks]):
            rows.append(fut.result())
            done += 1
            if done % 184 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)

    raw_df = pd.DataFrame(rows).sort_values(["regime", "N", "J", "seed"]).reset_index(drop=True)
    raw_df.to_csv(os.path.join(out_dir, "raw_runs.csv"), index=False)

    mcols = ["m_abs_mean", "susceptibility", "susceptibility_conn", "binder_u4", "m_acf1", "te_edge_excess"]
    grp = raw_df.groupby(["regime", "N", "J"])[mcols]
    summary_df = pd.concat(
        [
            grp.mean().add_suffix("_mean"),
            grp.std(ddof=1).add_suffix("_std"),
            (grp.std(ddof=1) / np.sqrt(len(seeds))).add_suffix("_sem"),
        ],
        axis=1,
    ).reset_index()
    summary_df.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    analysis = {
        "pure_noise": _analyze_regime(summary_df, "pure_noise", j_min_cross=1.5),
        "baseline": _analyze_regime(summary_df, "baseline", j_min_cross=2.3),
        "wall_seconds": round(time.time() - t0, 2),
        "n_runs": len(tasks),
    }
    with open(os.path.join(out_dir, "scaling_analysis_v2.json"), "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    print("\n" + "=" * 88)
    print("CONNECTED-CHI & PURE-NOISE FSS SUMMARY")
    print("=" * 88)
    for reg in ["pure_noise", "baseline"]:
        a = analysis[reg]
        print(f"\n[{reg.upper()}] chi ~ N^{a['chi_max_exponent']}, chi_conn ~ N^{a['chi_conn_max_exponent']}")
        print(f"  Binder crossings: {a['binder_crossings']}")
        for n_val, p in a["per_size_peaks"].items():
            print(
                f"  N={n_val:3d} | J*_chi={p['J_peak_chi']:.2f} ({p['chi_max']:6.2f}) | "
                f"J*_conn={p['J_peak_chi_conn']:.2f} ({p['chi_conn_max']:5.2f}) | "
                f"J*_TE={p['J_peak_te_edge']:.2f} ({p['te_edge_max']:+.4f}) | "
                f"U4(Jmin)={p['binder_u4_min_J']:+.3f}",
                flush=True,
            )

    fig_paths = [
        os.path.join(out_dir, "fig2_finite_size_scaling.png"),
        os.path.join(PROJECT_ROOT, "results", "finite_size_scaling", "fig2_finite_size_scaling.png"),
    ]
    make_figure(summary_df, analysis, fig_paths)
    print(f"\nSaved updated Figure 2 and logs in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
