"""
run_learning_agents.py — Experiment 4: Adaptive Learning-Agent Regime (TMLR Bridge).

Demonstrates that:
  (A) Stationary sweep over exploitation intensity beta_learn causes agents
      to endogenously learn herding postures via Boltzmann Q-learning on
      mark-to-market returns, pushing J_eff across the instability threshold
      detected by Delta-TE and CSD indicators.
  (B) Non-stationary ramp of beta_learn(t) from 0 -> 8 produces a dynamic
      regime shift where rolling-window Delta-TE(edge) and CSD ACF(1) surge
      ahead of macroscopic consensus lock-in.

Logs raw CSV, summary CSV, trajectory CSV, metadata JSON, and
fig4_learning_agents.png under results/learning_agents/.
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

from src.learning_model import AdaptiveMarketModel
from src.metrics import (
    compute_acf_lag,
    compute_market_observables,
    surrogate_te_test,
)


def _run_stationary_trial(task: dict) -> dict:
    beta_learn = float(task["beta_learn"])
    seed = int(task["seed"])

    model = AdaptiveMarketModel(
        n_noise=60,
        n_momentum=25,
        n_market_maker=15,
        j_herd=float(task["j_herd"]),
        beta_learn=beta_learn,
        learning_rate=float(task["learning_rate"]),
        reward_scale=float(task["reward_scale"]),
        herding_cost=float(task["herding_cost"]),
        avg_degree=8.0,
        price_impact=0.005,
        seed=seed,
    )

    n_steps = int(task["n_steps"])
    burn_in = int(task["burn_in"])
    for _ in range(n_steps):
        model.step()

    actions = model.get_agent_actions_array()[:, burn_in:]
    returns = model.get_price_returns()[burn_in:]
    herd_frac = float(np.mean(model.herding_fraction_history[burn_in:]))
    eff_j = float(np.mean(model.effective_j_history[burn_in:]))
    q_diff = float(np.mean(model.mean_q_diff_history[burn_in:]))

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

    return {
        "beta_learn": beta_learn,
        "seed": seed,
        "herding_fraction": herd_frac,
        "effective_J": eff_j,
        "mean_q_diff": q_diff,
        **obs,
    }


def _run_dynamic_ramp_trial(task: dict) -> pd.DataFrame:
    """Single trajectory with beta_learn(t) ramping 0 -> beta_max."""
    seed = int(task["seed"])
    n_steps = int(task["ramp_steps"])
    beta_max = float(task["beta_max"])
    window = int(task["window"])
    stride = int(task["stride"])

    model = AdaptiveMarketModel(
        n_noise=60,
        n_momentum=25,
        n_market_maker=15,
        j_herd=float(task["j_herd"]),
        beta_learn=0.0,
        learning_rate=float(task["learning_rate"]),
        reward_scale=float(task["reward_scale"]),
        herding_cost=float(task["herding_cost"]),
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

        # Rolling edge-level Delta-TE (fast discrete)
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


def make_figure(
    stat_summary: pd.DataFrame,
    ramp_summary: pd.DataFrame,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Endogenous Instability in Adaptive Boltzmann Q-Learning Agents (N=100, 8 seeds, 95% CI)",
        fontsize=13,
        fontweight="bold",
    )

    def band(ax, x, mean, sem, label, color, marker="o"):
        ci = 1.96 * sem
        ax.plot(x, mean, marker=marker, markersize=4, linewidth=2.0, color=color, label=label)
        ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.18)

    # Panel A: Learned Herding Fraction & Macro Order Parameter vs beta_learn
    ax = axes[0, 0]
    bs = stat_summary["beta_learn"].to_numpy()
    band(ax, bs, stat_summary["herding_fraction_mean"], stat_summary["herding_fraction_sem"],
         "Learned Herding Fraction <u_herd>", "teal")
    band(ax, bs, stat_summary["m_abs_mean_mean"], stat_summary["m_abs_mean_sem"],
         "Macro Order <|m|>", "navy", marker="s")
    ax.set_title("A. Endogenous Herding Emergence vs. Exploitation β_learn")
    ax.set_xlabel("Exploitation Intensity β_learn")
    ax.set_ylabel("Fraction / <|m|>")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel B: Susceptibility & Edge Delta-TE vs beta_learn
    ax = axes[0, 1]
    ax2 = ax.twinx()
    l1, = ax.plot(bs, stat_summary["susceptibility_mean"], "o-", color="purple",
                  linewidth=2.0, label="Susceptibility χ (left)")
    ax.fill_between(
        bs,
        stat_summary["susceptibility_mean"] - 1.96 * stat_summary["susceptibility_sem"],
        stat_summary["susceptibility_mean"] + 1.96 * stat_summary["susceptibility_sem"],
        color="purple", alpha=0.15,
    )
    l2, = ax2.plot(bs, stat_summary["te_agent_pairwise_excess_mean"], "s--", color="seagreen",
                   linewidth=2.0, label="Edge ΔTE (right)")
    ax2.fill_between(
        bs,
        stat_summary["te_agent_pairwise_excess_mean"] - 1.96 * stat_summary["te_agent_pairwise_excess_sem"],
        stat_summary["te_agent_pairwise_excess_mean"] + 1.96 * stat_summary["te_agent_pairwise_excess_sem"],
        color="seagreen", alpha=0.15,
    )
    ax.set_title("B. Phase Transition Detection in Learning Regime")
    ax.set_xlabel("Exploitation Intensity β_learn")
    ax.set_ylabel("Susceptibility χ", color="purple")
    ax2.set_ylabel("Edge ΔTE (nats)", color="seagreen")
    ax.legend(handles=[l1, l2], loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: Dynamic Ramp — Macro Order & Effective Coupling over Time
    ts = ramp_summary["t"].to_numpy()
    ax = axes[1, 0]
    band(ax, ts, ramp_summary["herding_fraction_mean"], ramp_summary["herding_fraction_sem"],
         "Herding Fraction <u_herd>", "teal", marker="")
    band(ax, ts, ramp_summary["m_abs_mean_mean"], ramp_summary["m_abs_mean_sem"],
         "Macro Order <|m|>", "navy", marker="")
    ax.set_title("C. Online Ramp β_learn(t): 0 → 2.4 (System State)")
    ax.set_xlabel("Time step t")
    ax.set_ylabel("Fraction / <|m|>")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel D: Dynamic Ramp — Rolling Early-Warning Signals (Delta-TE & ACF1 & Susceptibility)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1, = ax.plot(ts, ramp_summary["te_edge_excess_mean"], color="seagreen", linewidth=2.0,
                  label="Rolling Edge ΔTE (left)")
    ax.fill_between(
        ts,
        ramp_summary["te_edge_excess_mean"] - 1.96 * ramp_summary["te_edge_excess_sem"],
        ramp_summary["te_edge_excess_mean"] + 1.96 * ramp_summary["te_edge_excess_sem"],
        color="seagreen", alpha=0.18,
    )
    l2, = ax2.plot(ts, ramp_summary["susceptibility_mean"], color="purple", linestyle="--",
                   linewidth=2.0, label="Rolling Susceptibility χ (right)")
    ax2.fill_between(
        ts,
        ramp_summary["susceptibility_mean"] - 1.96 * ramp_summary["susceptibility_sem"],
        ramp_summary["susceptibility_mean"] + 1.96 * ramp_summary["susceptibility_sem"],
        color="purple", alpha=0.15,
    )
    ax.set_title("D. Online Rolling Early Warning (ΔTE & χ)")
    ax.set_xlabel("Time step t")
    ax.set_ylabel("Rolling Edge ΔTE (nats)", color="seagreen")
    ax2.set_ylabel("Rolling Susceptibility χ", color="purple")
    ax.legend(handles=[l1, l2], loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    out_dir = os.path.join(PROJECT_ROOT, "results", "learning_agents")
    os.makedirs(out_dir, exist_ok=True)

    config = {
        "experiment": "learning_agents",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "j_herd": 4.0,
        "learning_rate": 0.05,
        "reward_scale": 100.0,
        "herding_cost": 0.0,
        "beta_learn_grid": [0.0, 0.4, 0.8, 1.0, 1.2, 1.3, 1.35, 1.4, 1.45, 1.5, 1.6, 1.8, 2.2],
        "seeds": list(range(400, 408)),
        "n_steps": 3000,
        "burn_in": 600,
        "ramp_steps": 4000,
        "beta_max": 2.4,
        "window": 300,
        "stride": 40,
        "max_workers": min(6, max(1, (os.cpu_count() or 2) - 2)),
    }

    stat_tasks = []
    for b_val in config["beta_learn_grid"]:
        for seed in config["seeds"]:
            t = dict(config)
            t["beta_learn"] = b_val
            t["seed"] = seed
            stat_tasks.append(t)

    print(f"Launching Stationary Learning Sweep ({len(stat_tasks)} runs)...", flush=True)
    t0 = time.time()
    stat_rows = []
    with ProcessPoolExecutor(max_workers=config["max_workers"]) as pool:
        for fut in as_completed([pool.submit(_run_stationary_trial, t) for t in stat_tasks]):
            stat_rows.append(fut.result())

    stat_raw = pd.DataFrame(stat_rows).sort_values(["beta_learn", "seed"]).reset_index(drop=True)
    stat_raw.to_csv(os.path.join(out_dir, "stationary_raw.csv"), index=False)

    mcols = [c for c in stat_raw.columns if c not in ("beta_learn", "seed")]
    grp = stat_raw.groupby("beta_learn")[mcols]
    stat_summary = pd.concat(
        [
            grp.mean().add_suffix("_mean"),
            grp.std(ddof=1).add_suffix("_std"),
            (grp.std(ddof=1) / np.sqrt(len(config["seeds"]))).add_suffix("_sem"),
        ],
        axis=1,
    ).reset_index()
    stat_summary.to_csv(os.path.join(out_dir, "stationary_summary.csv"), index=False)

    print("\n" + "=" * 92)
    print("STATIONARY LEARNING SWEEP SUMMARY")
    print("=" * 92)
    for _, r in stat_summary.iterrows():
        print(
            f"beta_L={r['beta_learn']:4.1f} | f_herd={r['herding_fraction_mean']:.3f} | "
            f"J_eff={r['effective_J_mean']:.2f} | <|m|>={r['m_abs_mean_mean']:.3f} | "
            f"Chi={r['susceptibility_mean']:5.2f} | tau_int={r['m_tau_int_mean']:5.1f} | "
            f"dTE_edge={r['te_agent_pairwise_excess_mean']:+.4f} | "
            f"dTE_a2r={r['te_agent_to_return_excess_mean']:+.4f}",
            flush=True,
        )

    # Dynamic Ramp
    print(f"\nLaunching Dynamic Ramp Trajectory ({len(config['seeds'])} seeds)...", flush=True)
    ramp_tasks = [{**config, "seed": s} for s in config["seeds"]]
    ramp_dfs = []
    with ProcessPoolExecutor(max_workers=config["max_workers"]) as pool:
        for fut in as_completed([pool.submit(_run_dynamic_ramp_trial, t) for t in ramp_tasks]):
            ramp_dfs.append(fut.result())

    ramp_raw = pd.concat(ramp_dfs, ignore_index=True).sort_values(["t", "seed"]).reset_index(drop=True)
    ramp_raw.to_csv(os.path.join(out_dir, "ramp_raw.csv"), index=False)

    rcols = [c for c in ramp_raw.columns if c not in ("t", "seed")]
    rgrp = ramp_raw.groupby("t")[rcols]
    ramp_summary = pd.concat(
        [
            rgrp.mean().add_suffix("_mean"),
            rgrp.std(ddof=1).add_suffix("_std"),
            (rgrp.std(ddof=1) / np.sqrt(len(config["seeds"]))).add_suffix("_sem"),
        ],
        axis=1,
    ).reset_index()
    ramp_summary.to_csv(os.path.join(out_dir, "ramp_summary.csv"), index=False)

    fig_path = os.path.join(out_dir, "fig4_learning_agents.png")
    make_figure(stat_summary, ramp_summary, fig_path)

    wall_seconds = time.time() - t0
    metadata = {
        "config": config,
        "wall_seconds": round(wall_seconds, 2),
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
            "stationary_raw_csv": os.path.join(out_dir, "stationary_raw.csv"),
            "stationary_summary_csv": os.path.join(out_dir, "stationary_summary.csv"),
            "ramp_raw_csv": os.path.join(out_dir, "ramp_raw.csv"),
            "ramp_summary_csv": os.path.join(out_dir, "ramp_summary.csv"),
            "figure_png": fig_path,
        },
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nCompleted Learning Agents experiments in {wall_seconds:.1f}s.")


if __name__ == "__main__":
    main()
