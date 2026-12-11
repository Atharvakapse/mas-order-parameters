"""
sanity_check.py — Run the simulation at three herding values and verify
that we see the expected stylized facts (Cont-Bouchaud model):
  - h=0.0:  Independent agents → near-Gaussian returns
  - h=0.01: Near critical (1/N) → fat tails emerging
  - h=0.03: Supercritical → strong fat tails, giant cluster dominates

Generates a 3x3 figure:
  Row 1: Price trajectories
  Row 2: Return distributions (log-scale to see tails)
  Row 3: Absolute return autocorrelation (volatility clustering)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, norm

from src.model import MarketModel


def run_simulation(herding: float, n_steps: int = 5000, seed: int = 42):
    """Run a single simulation and return results."""
    model = MarketModel(
        n_noise=60,
        n_momentum=25,
        n_market_maker=15,
        herding=herding,
        mode="static_percolation",
        price_impact=0.01,
        seed=seed,
    )
    for _ in range(n_steps):
        model.step()

    returns = model.get_price_returns()
    prices = np.array(model.price_history)
    return prices, returns


def compute_autocorrelation(x, max_lag=50):
    """Compute autocorrelation of a time series."""
    x = x - np.mean(x)
    n = len(x)
    var = np.var(x)
    if var == 0:
        return np.zeros(max_lag)
    acf = np.correlate(x, x, mode='full') / (n * var)
    acf = acf[n - 1:]  # Take positive lags only
    return acf[:max_lag]


def main():
    # N=100 agents → percolation threshold ≈ 1/N = 0.01
    herding_values = [0.0, 0.01, 0.03]
    labels = ["h=0.0\n(independent)", "h=0.01\n(≈ critical)", "h=0.03\n(supercritical)"]
    n_steps = 5000

    print("Running simulations...")
    results = []
    for h in herding_values:
        print(f"  herding={h:.3f}...", end=" ", flush=True)
        prices, returns = run_simulation(h, n_steps=n_steps)
        # Clean up any NaN/inf
        clean_returns = returns[np.isfinite(returns)]
        if len(clean_returns) > 0:
            kurt = kurtosis(clean_returns)
            std = np.std(clean_returns)
        else:
            kurt = float('nan')
            std = float('nan')
        print(f"done. Kurtosis={kurt:.2f}, Std={std:.6f}, N_valid={len(clean_returns)}/{len(returns)}")
        results.append((prices, returns))

    # --- Plotting ---
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle("Sanity Check: Cont-Bouchaud Model — Stylized Facts vs. Herding", fontsize=14)

    for col, (h, label, (prices, returns)) in enumerate(
        zip(herding_values, labels, results)
    ):
        # Clean returns for analysis
        clean_returns = returns[np.isfinite(returns)]
        if len(clean_returns) < 10:
            for row in range(3):
                axes[row, col].text(0.5, 0.5, "Insufficient data",
                                     ha='center', va='center', transform=axes[row, col].transAxes)
                axes[row, col].set_title(label)
            continue

        # Row 1: Price trajectory
        ax = axes[0, col]
        clean_prices = prices[np.isfinite(prices)]
        ax.plot(clean_prices, linewidth=0.5, color='steelblue')
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Time step")
        ax.set_ylabel("Price")

        # Row 2: Return distribution (log-scale)
        ax = axes[1, col]
        # Trim extreme outliers for plotting (keep 99% of data)
        q01, q99 = np.percentile(clean_returns, [1, 99])
        plot_returns = clean_returns[(clean_returns >= q01) & (clean_returns <= q99)]
        if len(plot_returns) > 0:
            ax.hist(plot_returns, bins=100, density=True, alpha=0.7, color='steelblue',
                    label=f"Kurt={kurtosis(clean_returns):.1f}")
            # Overlay Gaussian
            x_range = np.linspace(plot_returns.min(), plot_returns.max(), 200)
            ax.plot(x_range, norm.pdf(x_range, clean_returns.mean(), clean_returns.std()),
                    'r-', linewidth=1.5, label="Gaussian")
            ax.set_yscale('log')
            ax.set_ylim(bottom=0.01)
            ax.set_xlabel("Return")
            ax.set_ylabel("Density (log)")
            ax.legend(fontsize=8)

        # Row 3: Absolute return autocorrelation (volatility clustering)
        ax = axes[2, col]
        abs_ret_acf = compute_autocorrelation(np.abs(clean_returns), max_lag=100)
        ax.bar(range(len(abs_ret_acf)), abs_ret_acf, width=1.0, color='steelblue',
               alpha=0.7)
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
        # 95% confidence band for white noise
        ci = 1.96 / np.sqrt(len(clean_returns))
        ax.axhline(y=ci, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.axhline(y=-ci, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Lag")
        ax.set_ylabel("|Return| ACF")
        ax.set_title("Volatility clustering")

    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sanity_check.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nPlot saved to {output_path}")
    plt.close()


if __name__ == "__main__":
    main()
