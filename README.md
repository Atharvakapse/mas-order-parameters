# Multi-Scale Information-Theoretic and Critical-Slowing-Down Order Parameters for Emergent Instability in Decentralized Multi-Agent Systems

**Author:** Atharva Kapse

We develop and evaluate surrogate-corrected multi-scale Transfer Entropy ($\Delta TE$) and Critical Slowing Down (CSD) as causally grounded order parameters and online early-warning indicators for emergent herding phase transitions across simulated kinetic and Boltzmann $Q$-learning multi-agent markets.

---

## Key Results (`2,226` Simulated Trajectories)

1. **Static Negative Control:** On memoryless Cont–Bouchaud bond percolation, return kurtosis jumps to `17.98` at $h_c = 1/N$ while lagged $\Delta TE$ collapses to zero, confirming that $\Delta TE$ isolates genuine temporal causal coupling rather than instantaneous variance.
2. **Multi-Scale Early-Warning Hierarchy ($N=100$, 170 runs):** Micro-to-macro $\Delta TE(a \to r)$ peaks earliest ($J = 2.15$), followed by edge $\Delta TE(j \to i)$ and downward $\Delta TE(M \to a)$ ($J = 2.75$), preceding macroscopic susceptibility $\chi$ (`26.21`) and exogenous shock recovery $\tau_{\text{shock}}$ (`78.90` steps) at $J^* = 2.90$.
3. **Finite-Size Scaling ($N \in \{50, 100, 250, 500\}$, 1,104 + 448 runs):** Pure-noise connected susceptibility scales as $\chi_{\text{conn},\max} \sim N^{0.499}$ (matching exact mean-field Ising random-graph scaling $N^{1/2}$, Binder crossing $J_c \in [1.82, 1.88]$), steepening to $N^{0.816}$ ($J_c \in [2.56, 2.78]$) under global price feedback.
4. **Causal Composition Ablation (384 runs):** Increasing momentum traders breaks symmetry early (shifting $J^*$ left to `1.50–1.90`), while increasing market makers delays instability beyond $J = 4.00$.
5. **Adaptive $Q$-Learning & Null-Controlled Online EWS (120 runs):** Evaluated against 8 non-tipping null trajectories and a naive time-clock baseline (`0.815–0.831` AUC), the composite $(\Delta TE + \chi + \rho_1)$ indicator achieves **`0.993 / 0.982 / 0.963`** ROC-AUC ($H=200/300/400$), **`8/8`** tipping detection at **`895.0`** steps mean lead time, and **`0/8`** null false alarms under LOSO 5%-FPR calibration.

---

## Repository Structure

```text
order-parameters-mas/
├── src/
│   ├── agents.py              # NoiseTrader, MomentumTrader, fundamentally anchored MarketMaker
│   ├── model.py               # MarketModel (kinetic sparse-graph & static Cont-Bouchaud modes)
│   ├── learning_model.py      # AdaptiveMarketModel (online Boltzmann Q-learning)
│   └── metrics.py             # Pure-Python KSG, Ross (2014), discrete TE, surrogates, CSD, Binder U4
├── experiments/
│   ├── run_sweep_csd_te.py    # N=100 fine sweep + shock-recovery CSD probes
│   ├── run_finite_size_scaling.py
│   ├── run_fss_connected.py   # Connected-chi & Pure-Noise vs. Baseline FSS
│   ├── run_causal_ablation.py # 4-composition causal mechanism ablation
│   ├── run_learning_agents.py # Stationary Q-learning sweep + online ramp
│   └── evaluate_early_warning.py # Non-tipping null controls, ROC-AUC, LOSO lead-time
├── results/                   # Logged raw CSVs, summary CSVs, metadata JSONs, 300-DPI figures
├── paper/
│   ├── overleaf_main.tex      # Self-contained single-file LaTeX manuscript (Overleaf-ready)
│   ├── main.tex               # LaTeX source referencing ../results/ figures
│   └── references.bib
├── sanity_check.py            # Static Cont-Bouchaud stylized-facts check
├── smoke_test_te.py           # Estimator calibration & kinetic smoke test
├── requirements.txt
└── .gitignore
```

---

## Setup & Reproduction

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Sanity check & estimator verification
python sanity_check.py
python smoke_test_te.py

# Reproduce all paper experiments & figures
python experiments/run_sweep_csd_te.py
python experiments/run_fss_connected.py
python experiments/run_causal_ablation.py
python experiments/run_learning_agents.py
python experiments/evaluate_early_warning.py
```

### Compiling the Paper on Overleaf
Upload `paper/overleaf_main.tex` as `main.tex` along with the 5 figure PNGs from `results/`:
- `results/sweep_N100_csd_te/fig1_order_parameters_csd.png`
- `results/finite_size_scaling/fig2_finite_size_scaling.png`
- `results/causal_ablation/fig3_causal_ablation.png`
- `results/learning_agents/fig4_learning_agents.png`
- `results/learning_agents/fig5_early_warning_benchmark.png`
