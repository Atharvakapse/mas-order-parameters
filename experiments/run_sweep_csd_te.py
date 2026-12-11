"""
run_sweep_csd_te.py — Fine-grid parameter sweep across social coupling J
measuring Transfer Entropy (micro, macro->micro, micro->macro),
unperturbed Critical Slowing Down (ACF1, tau_int, susceptibility),
and exogenous shock-recovery times (tau_shock).

Logs full per-seed raw data, grouped summary statistics (mean, std, SEM),
reproducibility metadata JSON, and a 300-DPI multi-panel figure to:
    results/sweep_N100_csd_te/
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


def _run_single_trial(task: dict) -> dict:
    """Worker function for a single (J, seed) simulation + shock recovery."""
    j_val = float(task["J"])
    seed = int(task["seed"])
    n_noise = int(task["n_noise"])
    n_momentum = int(task["n_momentum"])
    n_mm = int(task["n_market_maker"])
    n_steps = int(task["n_steps"])
    burn_in = int(task["burn_in"])
    n_shocks = int(task["n_shocks"])
    shock_window = int(task["shock_window"])
    shock_gap = int(task["shock_gap"])

    model = MarketModel(
        n_noise=n_noise,
        n_momentum=n_momentum,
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

    # Phase A: Stationary trajectory for TE & unperturbed CSD
    for _ in range(n_steps):
        model.step()

    actions = model.get_agent_actions_array()[:, burn_in:]
    returns = model.get_price_returns()[burn_in:]

    obs = compute_market_observables(
        actions,
        returns,
        edges=model.edge_list,
        n_sample_agents=6,
        n_sample_pairs=30,
        n_surrogates=10,
        n_workers=1,
        seed=seed,
    )

    # Phase B: Exogenous Shock Recovery (CSD perturbation probe)
    tau_int_shocks = []
    tau_e_shocks = []
    m_history = list(np.mean(actions[:, -40:], axis=0))

    for _ in range(n_shocks):
        # Equilibrate between shocks
        for _ in range(shock_gap):
            model.step()
            m_history.append(float(np.mean(model.prev_actions)))

        m_pre = float(np.mean(m_history[-40:]))
        shock_info = model.inject_shock(magnitude=5.0, agent_frac=0.35, direction=None)
        delta_0 = shock_info["m_post"] - m_pre

        post_m = []
        for _ in range(shock_window):
            model.step()
            m_now = float(np.mean(model.prev_actions))
            m_history.append(m_now)
            post_m.append(m_now)

        if abs(delta_0) > 1e-6:
            norm_res = [(m_val - m_pre) / delta_0 for m_val in post_m]
            # Integrated recovery time until first zero-crossing of residual
            tau_rec = 1.0  # t=0 contributes 1.0
            for val in norm_res:
                if val <= 0.0:
                    break
                tau_rec += min(val, 1.5)
            tau_int_shocks.append(float(tau_rec))

            # 1/e crossing time
            tau_e = float(shock_window)
            thresh = float(np.exp(-1.0))
            for step_idx, val in enumerate(norm_res, start=1):
                if val <= thresh:
                    tau_e = float(step_idx)
                    break
            tau_e_shocks.append(tau_e)
        else:
            tau_int_shocks.append(0.0)
            tau_e_shocks.append(0.0)

    row = {
        "J": j_val,
        "seed": seed,
        "n_total": model.n_total,
        **obs,
        "shock_tau_int": float(np.mean(tau_int_shocks)),
        "shock_tau_e": float(np.mean(tau_e_shocks)),
    }
    return row


def make_figure(summary_df: pd.DataFrame, out_path: str) -> None:
    """Create a publication-style 2x3 diagnostic figure with 95% CI bands."""
    js = summary_df["J"].to_numpy()

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    fig.suptitle(
        "Emergent Instability in Kinetic Multi-Agent Market (N=100, z=8, 10 seeds, 95% CI)",
        fontsize=14,
        fontweight="bold",
    )

    def plot_band(ax, col, label, color, marker="o"):
        mean = summary_df[f"{col}_mean"].to_numpy()
        ci = 1.96 * summary_df[f"{col}_sem"].to_numpy()
        ax.plot(js, mean, marker=marker, markersize=4.5, linewidth=2.0, color=color, label=label)
        ax.fill_between(js, mean - ci, mean + ci, color=color, alpha=0.2)

    # Locate peak susceptibility J* for visual reference
    j_star = float(js[np.argmax(summary_df["susceptibility_mean"].to_numpy())])

    # Panel 1: Macro Order Parameter |m| & Susceptibility
    ax = axes[0, 0]
    plot_band(ax, "m_abs_mean", "Order Parameter <|m|>", "navy")
    ax.axvline(j_star, color="gray", linestyle="--", alpha=0.6, label=f"Peak χ (J*={j_star:.2f})")
    ax.set_title("Macro Order Parameter <|m|>")
    ax.set_xlabel("Social Coupling J")
    ax.set_ylabel("<|m|>")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    plot_band(ax, "susceptibility", "Susceptibility χ = N·Var(m)", "purple")
    ax.axvline(j_star, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Order Susceptibility χ")
    ax.set_xlabel("Social Coupling J")
    ax.set_ylabel("χ")
    ax.grid(alpha=0.25)

    # Panel 3: Critical Slowing Down (Unperturbed tau_int & Shock recovery)
    ax = axes[0, 2]
    plot_band(ax, "m_tau_int", "Autocorr. Time τ_int(m)", "darkorange")
    plot_band(ax, "shock_tau_int", "Shock Recovery Time τ_shock", "crimson", marker="s")
    ax.axvline(j_star, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Critical Slowing Down: τ_int vs Shock Recovery")
    ax.set_xlabel("Social Coupling J")
    ax.set_ylabel("Relaxation Time (steps)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 4: Edge-level & Micro->Macro & Macro->Micro Transfer Entropy
    ax = axes[1, 0]
    plot_band(ax, "te_agent_pairwise_excess", "Edge ΔTE (neighbor j → i)", "seagreen")
    plot_band(ax, "te_macro_to_agent_excess", "Downward ΔTE (macro M → agent)", "darkcyan", marker="^")
    plot_band(ax, "te_agent_to_return_excess", "Upward ΔTE (agent → return)", "steelblue", marker="d")
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9)
    ax.axvline(j_star, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Surrogate-Corrected Transfer Entropy (ΔTE)")
    ax.set_xlabel("Social Coupling J")
    ax.set_ylabel("Excess TE (nats)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 5: Unperturbed CSD Early Warnings (m ACF1 & |r| ACF1)
    ax = axes[1, 1]
    plot_band(ax, "m_acf1", "Order ACF(1) ρ₁(m)", "firebrick")
    plot_band(ax, "abs_return_acf1", "Volatility Clustering |r| ACF(1)", "teal", marker="^")
    ax.axvline(j_star, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Autocorrelation Early-Warning Indicators")
    ax.set_xlabel("Social Coupling J")
    ax.set_ylabel("Lag-1 Autocorrelation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 6: Instantaneous Edge MI & Return Kurtosis
    ax = axes[1, 2]
    plot_band(ax, "mi_agent_pairwise", "Instantaneous Edge MI I(a_i; a_j)", "royalblue")
    ax.axvline(j_star, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Instantaneous Edge Mutual Information")
    ax.set_xlabel("Social Coupling J")
    ax.set_ylabel("MI (nats)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    out_dir = os.path.join(PROJECT_ROOT, "results", "sweep_N100_csd_te")
    os.makedirs(out_dir, exist_ok=True)

    config = {
        "experiment": "sweep_N100_csd_te",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "kinetic",
        "n_noise": 60,
        "n_momentum": 25,
        "n_market_maker": 15,
        "avg_degree": 8.0,
        "beta": 1.0,
        "strategy_weight": 1.0,
        "inactivity_bias": 0.0,
        "price_impact": 0.005,
        "n_steps": 2500,
        "burn_in": 300,
        "n_shocks": 4,
        "shock_gap": 120,
        "shock_window": 120,
        "J_grid": [
            0.0, 0.5, 1.0, 1.4, 1.8, 2.0, 2.15, 2.3, 2.4,
            2.5, 2.6, 2.75, 2.9, 3.1, 3.4, 3.7, 4.0,
        ],
        "seeds": list(range(100, 110)),
        "max_workers": min(6, max(1, (os.cpu_count() or 2) - 2)),
    }

    tasks = []
    for j_val in config["J_grid"]:
        for seed in config["seeds"]:
            t = dict(config)
            t["J"] = j_val
            t["seed"] = seed
            tasks.append(t)

    print(
        f"Launching {len(tasks)} runs ({len(config['J_grid'])} J values x {len(config['seeds'])} seeds) "
        f"on {config['max_workers']} workers...",
        flush=True,
    )
    t0 = time.time()
    rows = []
    completed = 0

    with ProcessPoolExecutor(max_workers=config["max_workers"]) as pool:
        futures = [pool.submit(_run_single_trial, t) for t in tasks]
        for fut in as_completed(futures):
            rows.append(fut.result())
            completed += 1
            if completed % 17 == 0 or completed == len(tasks):
                elapsed = time.time() - t0
                print(f"  Progress: {completed}/{len(tasks)} runs ({elapsed:.1f}s)", flush=True)

    wall_seconds = time.time() - t0
    raw_df = pd.DataFrame(rows).sort_values(["J", "seed"]).reset_index(drop=True)
    raw_path = os.path.join(out_dir, "raw_runs.csv")
    raw_df.to_csv(raw_path, index=False)

    # Aggregate summary (mean, std, sem)
    metric_cols = [c for c in raw_df.columns if c not in ("J", "seed", "n_total")]
    grouped = raw_df.groupby("J")[metric_cols]
    mean_df = grouped.mean().add_suffix("_mean")
    std_df = grouped.std(ddof=1).add_suffix("_std")
    sem_df = (grouped.std(ddof=1) / np.sqrt(len(config["seeds"]))).add_suffix("_sem")
    summary_df = pd.concat([mean_df, std_df, sem_df], axis=1).reset_index()

    summary_path = os.path.join(out_dir, "summary.csv")
    summary_df.to_csv(summary_path, index=False)

    # Print clean table
    print("\n" + "=" * 96)
    print("SUMMARY (mean across 10 seeds)")
    print("=" * 96)
    for _, r in summary_df.iterrows():
        print(
            f"J={r['J']:4.2f} | <|m|>={r['m_abs_mean_mean']:.3f} | "
            f"Chi={r['susceptibility_mean']:6.2f} | "
            f"m_ACF1={r['m_acf1_mean']:.3f} | "
            f"tau_int={r['m_tau_int_mean']:5.1f} | "
            f"tau_shk={r['shock_tau_int_mean']:5.2f} | "
            f"dTE_edge={r['te_agent_pairwise_excess_mean']:+.4f} | "
            f"dTE_M2a={r['te_macro_to_agent_excess_mean']:+.4f} | "
            f"dTE_a2r={r['te_agent_to_return_excess_mean']:+.4f}",
            flush=True,
        )

    fig_path = os.path.join(out_dir, "fig1_order_parameters_csd.png")
    make_figure(summary_df, fig_path)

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
            "figure_png": fig_path,
        },
    }
    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone in {wall_seconds:.1f}s ({wall_seconds / len(tasks):.2f}s/run).")
    print(f"Logged raw CSV, summary CSV, metadata JSON, and figure to:\n  {out_dir}")


if __name__ == "__main__":
    main()
