"""
run_causal_ablation.py — Experiment 3: Causal Mechanism Check.

Pre-registered hypothesis:
  - Increasing MomentumTrader share strengthens positive trend feedback,
    shifting the critical transition boundary J* LEFT (earlier instability).
  - Increasing MarketMaker share strengthens fundamental mean-reversion,
    shifting J* RIGHT (delayed/suppressed instability).

Compares 4 agent compositions at N=100 across J in [1.0, 4.0] (8 seeds each):
  1. Pure Noise       (100 Noise,  0 Momentum,  0 MarketMaker)
  2. Baseline Mixed   ( 60 Noise, 25 Momentum, 15 MarketMaker)
  3. Momentum-Heavy   ( 40 Noise, 50 Momentum, 10 MarketMaker)
  4. Stabilized (MM)  ( 40 Noise, 10 Momentum, 50 MarketMaker)

Logs raw CSV, summary CSV, metadata JSON, and fig3_causal_ablation.png
under results/causal_ablation/.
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


COMPOSITIONS = {
    "pure_noise": (100, 0, 0),
    "baseline": (60, 25, 15),
    "momentum_heavy": (40, 50, 10),
    "stabilized_mm": (40, 10, 50),
}


def _run_trial(task: dict) -> dict:
    regime = str(task["regime"])
    n_noise, n_mom, n_mm = COMPOSITIONS[regime]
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

    return {"regime": regime, "J": j_val, "seed": seed, **obs}


def make_figure(summary_df: pd.DataFrame, out_path: str) -> None:
    styles = {
        "pure_noise": ("Pure Noise (100/0/0)", "gray", "--", "o"),
        "baseline": ("Baseline (60/25/15)", "navy", "-", "o"),
        "momentum_heavy": ("Momentum-Heavy (40/50/10)", "crimson", "-", "^"),
        "stabilized_mm": ("Stabilized MM-Heavy (40/10/50)", "seagreen", "-", "s"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Causal Mechanism Ablation: Agent Composition Shifts the Transition Boundary (N=100, 8 seeds, 95% CI)",
        fontsize=13,
        fontweight="bold",
    )

    def plot_panel(ax, col, title, ylabel):
        for regime, (label, color, ls, marker) in styles.items():
            sub = summary_df[summary_df["regime"] == regime].sort_values("J")
            js = sub["J"].to_numpy()
            mean = sub[f"{col}_mean"].to_numpy()
            ci = 1.96 * sub[f"{col}_sem"].to_numpy()
            ax.plot(js, mean, linestyle=ls, marker=marker, markersize=4.2,
                    linewidth=2.0, color=color, label=label)
            ax.fill_between(js, mean - ci, mean + ci, color=color, alpha=0.14)
        ax.set_title(title)
        ax.set_xlabel("Social Coupling J")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    plot_panel(axes[0, 0], "susceptibility", "Order Susceptibility χ = N·Var(m)", "χ")
    plot_panel(axes[0, 1], "te_agent_pairwise_excess", "Edge ΔTE (neighbor j → i)", "Excess TE (nats)")
    plot_panel(axes[1, 0], "m_tau_int", "CSD Autocorrelation Time τ_int(m)", "τ_int (steps)")
    plot_panel(axes[1, 1], "m_abs_mean", "Macro Order Parameter <|m|>", "<|m|>")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    out_dir = os.path.join(PROJECT_ROOT, "results", "causal_ablation")
    os.makedirs(out_dir, exist_ok=True)

    config = {
        "experiment": "causal_ablation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "kinetic",
        "compositions": COMPOSITIONS,
        "J_grid": [1.0, 1.5, 1.9, 2.2, 2.45, 2.65, 2.8, 2.95, 3.1, 3.3, 3.6, 4.0],
        "seeds": list(range(300, 308)),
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
    for regime in COMPOSITIONS:
        for j_val in config["J_grid"]:
            for seed in config["seeds"]:
                t = dict(config)
                t["regime"] = regime
                t["J"] = j_val
                t["seed"] = seed
                tasks.append(t)

    print(
        f"Launching Causal Ablation: {len(tasks)} runs "
        f"({len(COMPOSITIONS)} regimes x {len(config['J_grid'])} J x {len(config['seeds'])} seeds) "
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
            if completed % 48 == 0 or completed == len(tasks):
                print(f"  Progress: {completed}/{len(tasks)} runs ({time.time() - t0:.1f}s)", flush=True)

    wall_seconds = time.time() - t0
    raw_df = pd.DataFrame(rows).sort_values(["regime", "J", "seed"]).reset_index(drop=True)
    raw_path = os.path.join(out_dir, "raw_runs.csv")
    raw_df.to_csv(raw_path, index=False)

    metric_cols = [c for c in raw_df.columns if c not in ("regime", "J", "seed")]
    grouped = raw_df.groupby(["regime", "J"])[metric_cols]
    mean_df = grouped.mean().add_suffix("_mean")
    std_df = grouped.std(ddof=1).add_suffix("_std")
    sem_df = (grouped.std(ddof=1) / np.sqrt(len(config["seeds"]))).add_suffix("_sem")
    summary_df = pd.concat([mean_df, std_df, sem_df], axis=1).reset_index()

    summary_path = os.path.join(out_dir, "summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("CAUSAL ABLATION PEAK SUMMARY")
    print("=" * 80)
    shifts = {}
    for regime in COMPOSITIONS:
        sub = summary_df[summary_df["regime"] == regime].sort_values("J")
        idx_chi = int(np.argmax(sub["susceptibility_mean"].to_numpy()))
        idx_te = int(np.argmax(sub["te_agent_pairwise_excess_mean"].to_numpy()))
        idx_tau = int(np.argmax(sub["m_tau_int_mean"].to_numpy()))
        shifts[regime] = {
            "J_peak_chi": float(sub["J"].iloc[idx_chi]),
            "chi_max": float(sub["susceptibility_mean"].iloc[idx_chi]),
            "J_peak_te_edge": float(sub["J"].iloc[idx_te]),
            "te_edge_max": float(sub["te_agent_pairwise_excess_mean"].iloc[idx_te]),
            "J_peak_tau_int": float(sub["J"].iloc[idx_tau]),
            "tau_int_max": float(sub["m_tau_int_mean"].iloc[idx_tau]),
        }
        s = shifts[regime]
        print(
            f"{regime:15s} | J*_chi={s['J_peak_chi']:.2f} (chi={s['chi_max']:5.2f}) | "
            f"J*_TE={s['J_peak_te_edge']:.2f} ({s['te_edge_max']:+.4f}) | "
            f"J*_tau={s['J_peak_tau_int']:.2f} ({s['tau_int_max']:5.1f})",
            flush=True,
        )

    fig_path = os.path.join(out_dir, "fig3_causal_ablation.png")
    make_figure(summary_df, fig_path)

    metadata = {
        "config": config,
        "peak_shifts": shifts,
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
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nCompleted Causal Ablation in {wall_seconds:.1f}s.")


if __name__ == "__main__":
    main()
