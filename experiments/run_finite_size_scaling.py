"""
run_finite_size_scaling.py — Experiment 2: Finite-Size Scaling (N in {50, 100, 250, 500}).

Tests whether the emergent phase transition sharpens with system size N:
  - Binder cumulant U_4(J, N) crossing to locate infinite-volume J_c
  - Power-law scaling of peak susceptibility chi_max(N) ~ N^(gamma/nu)
  - Scaling of CSD autocorrelation time tau_int(m)
  - Behavior of multi-scale Transfer Entropy peaks (edge j->i, M->a, a->r) across N

Logs raw CSV, summary CSV, scaling_analysis.json, metadata.json, and
fig2_finite_size_scaling.png under results/finite_size_scaling/.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mesa
import numpy as np
import pandas as pd
import scipy

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.metrics import compute_market_observables
from src.model import MarketModel


SIZE_CONFIGS = {
    50: (30, 12, 8),
    100: (60, 25, 15),
    250: (150, 62, 38),
    500: (300, 125, 75),
}


def _run_trial(task: dict) -> dict:
    n_total = int(task["N"])
    n_noise, n_mom, n_mm = SIZE_CONFIGS[n_total]
    j_val = float(task["J"])
    seed = int(task["seed"])

    model = MarketModel(
        n_noise=n_noise,
        n_momentum=n_mom,
        n_market_maker=n_mm,
        herding=j_val,
        mode="kinetic",
        avg_degree=task["avg_degree"],
        beta=task["beta"],
        strategy_weight=task["strategy_weight"],
        inactivity_bias=task["inactivity_bias"],
        price_impact=task["price_impact"],
        seed=seed,
    )

    n_steps = int(task["n_steps"])
    burn_in = int(task["burn_in"])
    for _ in range(n_steps):
        model.step()

    actions = model.get_agent_actions_array()[:, burn_in:]
    returns = model.get_price_returns()[burn_in:]

    obs = compute_market_observables(
        actions,
        returns,
        edges=model.edge_list,
        n_sample_agents=4,
        n_sample_pairs=40,
        n_surrogates=8,
        n_workers=1,
        compute_macro_to_agent=True,
        seed=seed,
    )

    return {"N": n_total, "J": j_val, "seed": seed, **obs}


def estimate_binder_crossing(summary_df: pd.DataFrame) -> dict:
    """Estimate Binder cumulant U_4 crossing J_c between successive N sizes."""
    sizes = sorted(summary_df["N"].unique())
    crossings = {}
    for n1, n2 in zip(sizes[:-1], sizes[1:]):
        df1 = summary_df[summary_df["N"] == n1].sort_values("J")
        df2 = summary_df[summary_df["N"] == n2].sort_values("J")
        js = df1["J"].to_numpy()
        diff = df1["binder_u4_mean"].to_numpy() - df2["binder_u4_mean"].to_numpy()
        # Look for crossing in the critical region J >= 1.9
        cands = []
        for i in range(len(js) - 1):
            if js[i] < 1.8:
                continue
            if diff[i] == 0.0:
                cands.append(float(js[i]))
            elif diff[i] * diff[i + 1] < 0:
                frac = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
                j_cross = float(js[i] + frac * (js[i + 1] - js[i]))
                cands.append(j_cross)
        crossings[f"{int(n1)}_vs_{int(n2)}"] = cands
    return crossings


def analyze_scaling(summary_df: pd.DataFrame) -> dict:
    """Compute peak locations and log-log scaling exponents vs N."""
    sizes = sorted(summary_df["N"].unique())
    chi_max = []
    tau_max = []
    peaks = {}

    for n_val in sizes:
        sub = summary_df[summary_df["N"] == n_val].sort_values("J")
        idx_chi = int(np.argmax(sub["susceptibility_mean"].to_numpy()))
        idx_tau = int(np.argmax(sub["m_tau_int_mean"].to_numpy()))
        idx_te_edge = int(np.argmax(sub["te_agent_pairwise_excess_mean"].to_numpy()))
        idx_te_m2a = int(np.argmax(sub["te_macro_to_agent_excess_mean"].to_numpy()))
        idx_te_a2r = int(np.argmax(sub["te_agent_to_return_excess_mean"].to_numpy()))

        chi_val = float(sub["susceptibility_mean"].iloc[idx_chi])
        tau_val = float(sub["m_tau_int_mean"].iloc[idx_tau])
        chi_max.append(chi_val)
        tau_max.append(tau_val)

        peaks[int(n_val)] = {
            "J_peak_chi": float(sub["J"].iloc[idx_chi]),
            "chi_max": chi_val,
            "J_peak_tau_int": float(sub["J"].iloc[idx_tau]),
            "tau_int_max": tau_val,
            "J_peak_te_edge": float(sub["J"].iloc[idx_te_edge]),
            "te_edge_max": float(sub["te_agent_pairwise_excess_mean"].iloc[idx_te_edge]),
            "J_peak_te_M2a": float(sub["J"].iloc[idx_te_m2a]),
            "te_M2a_max": float(sub["te_macro_to_agent_excess_mean"].iloc[idx_te_m2a]),
            "J_peak_te_a2r": float(sub["J"].iloc[idx_te_a2r]),
            "te_a2r_max": float(sub["te_agent_to_return_excess_mean"].iloc[idx_te_a2r]),
        }

    log_n = np.log(np.array(sizes, dtype=np.float64))
    gamma_over_nu, chi_intercept = np.polyfit(log_n, np.log(np.array(chi_max)), 1)
    z_dyn_exp, tau_intercept = np.polyfit(log_n, np.log(np.array(tau_max)), 1)

    return {
        "per_size_peaks": peaks,
        "chi_max_exponent_gamma_over_nu": float(gamma_over_nu),
        "chi_max_prefactor": float(np.exp(chi_intercept)),
        "tau_int_max_exponent": float(z_dyn_exp),
        "binder_crossings": estimate_binder_crossing(summary_df),
    }


def make_figure(summary_df: pd.DataFrame, scaling: dict, out_path: str) -> None:
    sizes = sorted(summary_df["N"].unique())
    colors = {50: "#1f77b4", 100: "#ff7f0e", 250: "#2ca02c", 500: "#d62728"}

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    fig.suptitle(
        "Finite-Size Scaling Analysis (N ∈ {50, 100, 250, 500}, z=8, 8 seeds, 95% CI)",
        fontsize=14,
        fontweight="bold",
    )

    def plot_by_size(ax, col, title, ylabel):
        for n_val in sizes:
            sub = summary_df[summary_df["N"] == n_val].sort_values("J")
            js = sub["J"].to_numpy()
            mean = sub[f"{col}_mean"].to_numpy()
            ci = 1.96 * sub[f"{col}_sem"].to_numpy()
            ax.plot(js, mean, marker="o", markersize=3.8, linewidth=1.8, color=colors[n_val], label=f"N={int(n_val)}")
            ax.fill_between(js, mean - ci, mean + ci, color=colors[n_val], alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel("Social Coupling J")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    plot_by_size(axes[0, 0], "m_abs_mean", "Macro Order Parameter <|m|>", "<|m|>")
    plot_by_size(axes[0, 1], "binder_u4", "Binder Cumulant U₄(J, N)", "U₄")
    plot_by_size(axes[0, 2], "susceptibility", "Order Susceptibility χ = N·Var(m)", "χ")
    plot_by_size(axes[1, 0], "te_agent_pairwise_excess", "Edge ΔTE (neighbor j → i)", "Excess TE (nats)")
    plot_by_size(axes[1, 1], "m_tau_int", "Autocorrelation Time τ_int(m)", "τ_int (steps)")

    # Panel 6: Log-Log Power-Law Scaling of chi_max and tau_max vs N
    ax = axes[1, 2]
    n_arr = np.array(sizes, dtype=np.float64)
    chi_max = np.array([scaling["per_size_peaks"][int(n)]["chi_max"] for n in sizes])
    tau_max = np.array([scaling["per_size_peaks"][int(n)]["tau_int_max"] for n in sizes])
    exp_chi = scaling["chi_max_exponent_gamma_over_nu"]
    exp_tau = scaling["tau_int_max_exponent"]

    ax.loglog(n_arr, chi_max, "o-", color="purple", linewidth=2.0,
              label=f"χ_max ~ N^{exp_chi:.2f}")
    ax.loglog(n_arr, tau_max, "s--", color="darkorange", linewidth=2.0,
              label=f"τ_int,max ~ N^{exp_tau:.2f}")
    ax.set_title("Finite-Size Power-Law Scaling (log-log)")
    ax.set_xlabel("System Size N")
    ax.set_ylabel("Peak Value")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    out_dir = os.path.join(PROJECT_ROOT, "results", "finite_size_scaling")
    os.makedirs(out_dir, exist_ok=True)

    config = {
        "experiment": "finite_size_scaling",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "kinetic",
        "N_grid": [50, 100, 250, 500],
        "J_grid": [
            1.0, 1.5, 1.9, 2.2, 2.4, 2.55, 2.7,
            2.8, 2.9, 3.0, 3.15, 3.3, 3.6, 4.0,
        ],
        "seeds": list(range(200, 208)),
        "avg_degree": 8.0,
        "beta": 1.0,
        "strategy_weight": 1.0,
        "inactivity_bias": 0.0,
        "price_impact": 0.005,
        "n_steps": 2500,
        "burn_in": 400,
        "max_workers": min(6, max(1, (os.cpu_count() or 2) - 2)),
    }

    tasks = []
    for n_val in config["N_grid"]:
        for j_val in config["J_grid"]:
            for seed in config["seeds"]:
                t = dict(config)
                t["N"] = n_val
                t["J"] = j_val
                t["seed"] = seed
                tasks.append(t)

    print(
        f"Launching Finite-Size Scaling: {len(tasks)} runs "
        f"({len(config['N_grid'])} sizes x {len(config['J_grid'])} J x {len(config['seeds'])} seeds) "
        f"on {config['max_workers']} workers...",
        flush=True,
    )
    t0 = time.time()
    rows = []
    completed = 0

    with ProcessPoolExecutor(max_workers=config["max_workers"]) as pool:
        futures = [pool.submit(_run_trial, t) for t in tasks]
        for fut in as_completed(futures):
            rows.append(fut.result())
            completed += 1
            if completed % 56 == 0 or completed == len(tasks):
                print(f"  Progress: {completed}/{len(tasks)} runs ({time.time() - t0:.1f}s)", flush=True)

    wall_seconds = time.time() - t0
    raw_df = pd.DataFrame(rows).sort_values(["N", "J", "seed"]).reset_index(drop=True)
    raw_path = os.path.join(out_dir, "raw_runs.csv")
    raw_df.to_csv(raw_path, index=False)

    metric_cols = [c for c in raw_df.columns if c not in ("N", "J", "seed")]
    grouped = raw_df.groupby(["N", "J"])[metric_cols]
    mean_df = grouped.mean().add_suffix("_mean")
    std_df = grouped.std(ddof=1).add_suffix("_std")
    sem_df = (grouped.std(ddof=1) / np.sqrt(len(config["seeds"]))).add_suffix("_sem")
    summary_df = pd.concat([mean_df, std_df, sem_df], axis=1).reset_index()

    summary_path = os.path.join(out_dir, "summary.csv")
    summary_df.to_csv(summary_path, index=False)

    scaling = analyze_scaling(summary_df)
    scaling_path = os.path.join(out_dir, "scaling_analysis.json")
    with open(scaling_path, "w", encoding="utf-8") as f:
        json.dump(scaling, f, indent=2)

    print("\n" + "=" * 88)
    print("FINITE-SIZE SCALING SUMMARY")
    print("=" * 88)
    for n_val, p in scaling["per_size_peaks"].items():
        print(
            f"N={n_val:3d} | J*_chi={p['J_peak_chi']:.2f} (chi_max={p['chi_max']:6.2f}) | "
            f"J*_tau={p['J_peak_tau_int']:.2f} (tau_max={p['tau_int_max']:6.1f}) | "
            f"J*_TE_edge={p['J_peak_te_edge']:.2f} ({p['te_edge_max']:+.4f}) | "
            f"J*_TE_a2r={p['J_peak_te_a2r']:.2f} ({p['te_a2r_max']:+.4f})",
            flush=True,
        )
    print(f"Power-law exponents: chi_max ~ N^{scaling['chi_max_exponent_gamma_over_nu']:.3f}, "
          f"tau_int,max ~ N^{scaling['tau_int_max_exponent']:.3f}")
    print(f"Binder crossings: {scaling['binder_crossings']}")

    fig_path = os.path.join(out_dir, "fig2_finite_size_scaling.png")
    make_figure(summary_df, scaling, fig_path)

    metadata = {
        "config": config,
        "wall_seconds": round(wall_seconds, 2),
        "seconds_per_run": round(wall_seconds / len(tasks), 3),
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "mesa": mesa.__version__,
        },
        "outputs": {
            "raw_runs_csv": raw_path,
            "summary_csv": summary_path,
            "scaling_analysis_json": scaling_path,
            "figure_png": fig_path,
        },
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nCompleted Finite-Size Scaling in {wall_seconds:.1f}s ({wall_seconds / len(tasks):.2f}s/run).")


if __name__ == "__main__":
    main()
