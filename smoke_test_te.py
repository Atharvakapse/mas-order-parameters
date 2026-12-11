"""
smoke_test_te.py — Smoke Test A (Kinetic Coupled Multi-Agent Market):
  1. Verify pure-Python KSG Transfer Entropy estimator against exact
     analytical ground truth on a coupled linear-Gaussian AR(1) system.
  2. Measure TE (edge-level agent->agent, agent->return, macro->return),
     surrogate-excess TE, instantaneous MI, susceptibility, volatility
     clustering, and kurtosis across social coupling J in [0.0, 4.0].
"""

from __future__ import annotations

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.metrics import (
    compute_market_observables,
    surrogate_te_test,
    transfer_entropy_binned,
)
from src.model import MarketModel


def verify_estimator_on_ground_truth() -> None:
    """
    Test KSG & binned TE on Y_t = 0.5 Y_{t-1} + c X_{t-1} + eps_t,
    where X_t ~ N(0, 1) i.i.d. and eps_t ~ N(0, 1) i.i.d.
    Exact analytical TE(X -> Y) = 0.5 * ln(1 + c^2) nats.
    """
    print("=" * 76)
    print("PART 1: Estimator Verification on Linear-Gaussian AR(1) Ground Truth")
    print("=" * 76)

    rng = np.random.default_rng(123)
    n_steps = 5000
    for c in [0.0, 0.5, 1.0]:
        x = rng.normal(0.0, 1.0, size=n_steps)
        eps = rng.normal(0.0, 1.0, size=n_steps)
        y = np.zeros(n_steps)
        for t in range(1, n_steps):
            y[t] = 0.5 * y[t - 1] + c * x[t - 1] + eps[t]

        exact_te = 0.5 * np.log(1.0 + c**2)
        res_ksg = surrogate_te_test(x, y, estimator="ksg", n_surrogates=20, seed=42, k=1, l=1, k_nn=4)
        te_bin = transfer_entropy_binned(x, y, n_bins=7, k=1, l=1)
        print(
            f"  c={c:.1f} | Exact={exact_te:.4f} | KSG={res_ksg['te']:.4f} "
            f"(Surr={res_ksg['surr_mean']:.4f}, Excess={res_ksg['te_excess']:.4f}, "
            f"z={res_ksg['z_score']:.2f}, p={res_ksg['p_value']:.3f}) | "
            f"Binned(7)={te_bin:.4f}",
            flush=True,
        )


def run_market_smoke_test() -> None:
    print("\n" + "=" * 76)
    print("PART 2: Kinetic MarketModel Smoke Test A (N=100, deg=8, burn_in=200)")
    print("=" * 76)

    coupling_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    n_steps = 2500
    burn_in = 200
    seeds = [42, 43, 44]

    summary = []
    t0 = time.time()

    for j_val in coupling_values:
        seed_metrics = []
        for seed in seeds:
            model = MarketModel(
                n_noise=60,
                n_momentum=25,
                n_market_maker=15,
                herding=j_val,
                mode="kinetic",
                avg_degree=8.0,
                seed=seed,
            )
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
                seed=seed,
            )
            seed_metrics.append(obs)

        agg = {
            key: (
                float(np.nanmean([m[key] for m in seed_metrics])),
                float(np.nanstd([m[key] for m in seed_metrics])),
            )
            for key in seed_metrics[0]
        }
        agg["J"] = (j_val, 0.0)
        summary.append(agg)

        print(
            f"J={j_val:.1f} | Kurt={agg['kurtosis'][0]:5.2f} | "
            f"Chi={agg['susceptibility'][0]:6.2f} | "
            f"|r|ACF1={agg['abs_return_acf1'][0]:6.3f} | "
            f"MI_edge={agg['mi_agent_pairwise'][0]:.4f} | "
            f"TE_exc(edge)={agg['te_agent_pairwise_excess'][0]:+.4f} | "
            f"TE_exc(a->r)={agg['te_agent_to_return_excess'][0]:+.4f} | "
            f"TE_exc(M->r)={agg['te_macro_to_return_excess'][0]:+.4f}",
            flush=True,
        )

    print(f"\nCompleted smoke test in {time.time() - t0:.1f}s.", flush=True)

    # Plot 2x2 summary
    js = [s["J"][0] for s in summary]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Smoke Test A: Kinetic Coupled MarketModel (N=100, z=8, 3 seeds)", fontsize=13)

    def plot_metric(ax, key, title, ylabel, color="steelblue"):
        means = [s[key][0] for s in summary]
        stds = [s[key][1] for s in summary]
        ax.errorbar(js, means, yerr=stds, marker="o", capsize=4, color=color, linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("Social Coupling J")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    plot_metric(axes[0, 0], "susceptibility", "Order Susceptibility χ = N·Var(m)", "χ", "purple")
    plot_metric(axes[0, 1], "abs_return_acf1", "Volatility Clustering |r| Lag-1 ACF", "|r| ACF(1)", "teal")
    plot_metric(axes[1, 0], "kurtosis", "Return Excess Kurtosis", "Kurtosis", "darkorange")

    ax = axes[1, 1]
    for key, label, col in [
        ("te_agent_pairwise_excess", "Excess TE (edge neighbor j -> i)", "seagreen"),
        ("te_agent_to_return_excess", "Excess TE (agent -> return)", "steelblue"),
        ("te_macro_to_return_excess", "Excess TE (macro -> return)", "crimson"),
    ]:
        means = [s[key][0] for s in summary]
        stds = [s[key][1] for s in summary]
        ax.errorbar(js, means, yerr=stds, marker="o", capsize=3, label=label, color=col, linewidth=1.8)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_title("Surrogate-Corrected Transfer Entropy (ΔTE)")
    ax.set_xlabel("Social Coupling J")
    ax.set_ylabel("Excess TE (nats)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_test_te.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved to {out_path}")


if __name__ == "__main__":
    verify_estimator_on_ground_truth()
    run_market_smoke_test()
