"""
metrics.py — Information-theoretic and statistical-physics metrics for
order-parameter analysis in multi-agent market simulations.

Implements:
  - Pure-Python KSG (Kraskov-Stögbauer-Grassberger / Frenzel-Pompe)
    Mutual Information and Conditional Mutual Information / Transfer Entropy.
  - Quantile-binned Transfer Entropy for cross-checking.
  - Time-shuffled surrogate significance testing (null control).
  - Macroscopic market observables (kurtosis, susceptibility, volatility
    clustering, instantaneous MI, and lagged TE).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import kurtosis


def _prepare_array(arr: np.ndarray) -> np.ndarray:
    """Ensure 2D float64 array of shape (N, d)."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def _standardize_and_jitter(
    arr: np.ndarray,
    noise: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Z-score each column (safe for zero-variance columns) and add tiny jitter."""
    out = arr.copy()
    mean = out.mean(axis=0)
    std = out.std(axis=0)
    nonzero = std > 0
    out[:, nonzero] = (out[:, nonzero] - mean[nonzero]) / std[nonzero]
    out[:, ~nonzero] = 0.0
    if noise > 0:
        out += rng.normal(0.0, noise, size=out.shape)
    return out


def mi_ksg(
    x: np.ndarray,
    y: np.ndarray,
    k_nn: int = 4,
    noise: float = 1e-8,
    rng: np.random.Generator | None = None,
    n_workers: int = 1,
) -> float:
    """
    Estimate Mutual Information I(X; Y) in nats using KSG Algorithm 1.

    Reference:
        Kraskov, Stögbauer, Grassberger (2004), Phys. Rev. E 69, 066138.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    x_arr = _standardize_and_jitter(_prepare_array(x), noise, rng)
    y_arr = _standardize_and_jitter(_prepare_array(y), noise, rng)
    n = x_arr.shape[0]
    if n <= k_nn + 1:
        return 0.0

    joint = np.hstack([x_arr, y_arr])
    tree_joint = cKDTree(joint)
    dists, _ = tree_joint.query(joint, k=k_nn + 1, p=np.inf, workers=n_workers)
    eps = dists[:, -1]

    # Strict inequality < eps in marginal spaces; query_ball_point uses <= r
    radii = np.where(eps > 0, np.nextafter(eps, 0.0), 0.0)

    nx_plus_1 = cKDTree(x_arr).query_ball_point(
        x_arr, r=radii, p=np.inf, return_length=True, workers=n_workers
    )
    ny_plus_1 = cKDTree(y_arr).query_ball_point(
        y_arr, r=radii, p=np.inf, return_length=True, workers=n_workers
    )

    nx_plus_1 = np.maximum(nx_plus_1, 1)
    ny_plus_1 = np.maximum(ny_plus_1, 1)

    mi = digamma(k_nn) + digamma(n) - np.mean(digamma(nx_plus_1) + digamma(ny_plus_1))
    return float(mi)


def cmi_ksg(
    s: np.ndarray,
    t: np.ndarray,
    c: np.ndarray | None = None,
    k_nn: int = 4,
    noise: float = 1e-8,
    rng: np.random.Generator | None = None,
    n_workers: int = 1,
) -> float:
    """
    Estimate Conditional Mutual Information I(S; T | C) in nats using the
    Frenzel-Pompe (2007) KSG-1 extension.

    Reference:
        Frenzel & Pompe (2007), Phys. Rev. Lett. 99, 204101.
    """
    if c is None:
        return mi_ksg(s, t, k_nn=k_nn, noise=noise, rng=rng, n_workers=n_workers)

    if rng is None:
        rng = np.random.default_rng(0)

    s_arr = _standardize_and_jitter(_prepare_array(s), noise, rng)
    t_arr = _standardize_and_jitter(_prepare_array(t), noise, rng)
    c_arr = _standardize_and_jitter(_prepare_array(c), noise, rng)
    n = s_arr.shape[0]
    if n <= k_nn + 1:
        return 0.0

    joint = np.hstack([s_arr, t_arr, c_arr])
    sc = np.hstack([s_arr, c_arr])
    tc = np.hstack([t_arr, c_arr])

    dists, _ = cKDTree(joint).query(joint, k=k_nn + 1, p=np.inf, workers=n_workers)
    eps = dists[:, -1]
    radii = np.where(eps > 0, np.nextafter(eps, 0.0), 0.0)

    nsc_plus_1 = np.maximum(
        cKDTree(sc).query_ball_point(sc, r=radii, p=np.inf, return_length=True, workers=n_workers), 1
    )
    ntc_plus_1 = np.maximum(
        cKDTree(tc).query_ball_point(tc, r=radii, p=np.inf, return_length=True, workers=n_workers), 1
    )
    nc_plus_1 = np.maximum(
        cKDTree(c_arr).query_ball_point(c_arr, r=radii, p=np.inf, return_length=True, workers=n_workers), 1
    )

    cmi = digamma(k_nn) + np.mean(
        digamma(nc_plus_1) - digamma(nsc_plus_1) - digamma(ntc_plus_1)
    )
    return float(cmi)


def _embed_te(
    source: np.ndarray,
    target: np.ndarray,
    k: int = 1,
    l: int = 1,
    delay: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build aligned arrays (S_past, T_present, T_past) for Transfer Entropy:
        TE_{X -> Y}(k, l, delay) = I(X_{t-delay}^{(l)}; Y_t | Y_{t-1}^{(k)}).
    """
    x = np.asarray(source, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    n = min(len(x), len(y))
    x = x[:n]
    y = y[:n]

    start = max(k, delay + l - 1)
    if n <= start + 2:
        raise ValueError(f"Time series too short ({n}) for embedding k={k}, l={l}, delay={delay}.")

    idx = np.arange(start, n)
    t_present = y[idx][:, None]
    t_past = np.column_stack([y[idx - lag] for lag in range(1, k + 1)])
    s_past = np.column_stack([x[idx - delay - lag] for lag in range(l)])
    return s_past, t_present, t_past


def transfer_entropy_ksg(
    source: np.ndarray,
    target: np.ndarray,
    k: int = 1,
    l: int = 1,
    delay: int = 1,
    k_nn: int = 4,
    noise: float = 1e-8,
    rng: np.random.Generator | None = None,
) -> float:
    """Compute Transfer Entropy TE(source -> target) in nats via KSG."""
    s_past, t_present, t_past = _embed_te(source, target, k=k, l=l, delay=delay)
    return cmi_ksg(s_past, t_present, t_past, k_nn=k_nn, noise=noise, rng=rng)


def _discretize_series(arr: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Discretize a 1D series; preserve exact categories if already few unique values."""
    arr = np.asarray(arr, dtype=np.float64)
    uniq = np.unique(arr)
    if len(uniq) <= n_bins:
        return np.searchsorted(uniq, arr)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(arr, quantiles)
    # Deduplicate edges in case of ties (e.g. many zeros)
    edges = np.unique(edges)
    if len(edges) <= 2:
        return (arr > np.median(arr)).astype(int)
    return np.digitize(arr, edges[1:-1], right=False)


def transfer_entropy_binned(
    source: np.ndarray,
    target: np.ndarray,
    n_bins: int = 5,
    k: int = 1,
    l: int = 1,
    delay: int = 1,
) -> float:
    """Compute plug-in discrete/quantile-binned Transfer Entropy in nats."""
    x_d = _discretize_series(source, n_bins=n_bins)
    y_d = _discretize_series(target, n_bins=n_bins)
    s_past, t_present, t_past = _embed_te(x_d, y_d, k=k, l=l, delay=delay)

    # Encode each tuple row as an integer state
    def encode(mat: np.ndarray) -> np.ndarray:
        mat_i = mat.astype(np.int64)
        _, inv = np.unique(mat_i, axis=0, return_inverse=True)
        return inv

    s_id = encode(s_past)
    t_id = encode(t_present)
    c_id = encode(t_past)
    n = len(s_id)

    # Count joint and marginal frequencies
    def entropy_from_ids(*cols: np.ndarray) -> float:
        stacked = np.column_stack(cols)
        _, counts = np.unique(stacked, axis=0, return_counts=True)
        probs = counts / n
        return float(-np.sum(probs * np.log(probs)))

    # I(S; T | C) = H(S, C) + H(T, C) - H(S, T, C) - H(C)
    h_sc = entropy_from_ids(s_id, c_id)
    h_tc = entropy_from_ids(t_id, c_id)
    h_stc = entropy_from_ids(s_id, t_id, c_id)
    h_c = entropy_from_ids(c_id)
    return max(0.0, h_sc + h_tc - h_stc - h_c)


def _entropy_from_int_codes(codes: np.ndarray) -> float:
    """Fast Shannon entropy in nats from non-negative 1D integer state codes."""
    counts = np.bincount(codes)
    counts = counts[counts > 0]
    probs = counts / codes.size
    return float(-np.sum(probs * np.log(probs)))


def mi_discrete(x: np.ndarray, y: np.ndarray) -> float:
    """Fast exact discrete Mutual Information I(X; Y) in nats."""
    _, x_id = np.unique(np.asarray(x), return_inverse=True)
    _, y_id = np.unique(np.asarray(y), return_inverse=True)
    ky = int(y_id.max()) + 1 if y_id.size else 1
    hx = _entropy_from_int_codes(x_id)
    hy = _entropy_from_int_codes(y_id)
    hxy = _entropy_from_int_codes(x_id * ky + y_id)
    return max(0.0, hx + hy - hxy)


def transfer_entropy_discrete(
    source: np.ndarray,
    target: np.ndarray,
    k: int = 1,
    l: int = 1,
    delay: int = 1,
) -> float:
    """Fast exact plug-in discrete Transfer Entropy TE(source -> target) in nats."""
    _, x_id = np.unique(np.asarray(source), return_inverse=True)
    _, y_id = np.unique(np.asarray(target), return_inverse=True)
    kx = int(x_id.max()) + 1 if x_id.size else 1
    ky = int(y_id.max()) + 1 if y_id.size else 1

    n = min(len(x_id), len(y_id))
    start = max(k, delay + l - 1)
    idx = np.arange(start, n)

    t_id = y_id[idx]
    c_id = np.zeros(len(idx), dtype=np.int64)
    base_c = 1
    for lag in range(1, k + 1):
        c_id += y_id[idx - lag] * base_c
        base_c *= ky

    s_id = np.zeros(len(idx), dtype=np.int64)
    base_s = 1
    for lag in range(l):
        s_id += x_id[idx - delay - lag] * base_s
        base_s *= kx

    h_sc = _entropy_from_int_codes(s_id * base_c + c_id)
    h_tc = _entropy_from_int_codes(t_id * base_c + c_id)
    h_stc = _entropy_from_int_codes((s_id * ky + t_id) * base_c + c_id)
    h_c = _entropy_from_int_codes(c_id)
    return max(0.0, h_sc + h_tc - h_stc - h_c)


def mi_ross(
    discrete_s: np.ndarray,
    continuous_z: np.ndarray,
    k_nn: int = 4,
    noise: float = 1e-8,
    rng: np.random.Generator | None = None,
    _tree_all: cKDTree | None = None,
    _z_arr: np.ndarray | None = None,
    n_workers: int = 1,
) -> float:
    """
    Exact discrete-continuous Mutual Information I(S; Z) in nats via Ross (2014).

    Reference:
        Ross (2014), PLoS ONE 9(2): e87357.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    s_arr = np.asarray(discrete_s)
    if _z_arr is None:
        z_arr = _standardize_and_jitter(_prepare_array(continuous_z), noise, rng)
    else:
        z_arr = _z_arr

    n = len(s_arr)
    if n <= k_nn + 1:
        return 0.0

    tree_all = _tree_all if _tree_all is not None else cKDTree(z_arr)
    _, s_codes = np.unique(s_arr, return_inverse=True)
    n_classes = int(s_codes.max()) + 1
    if n_classes <= 1:
        return 0.0

    d_all = np.zeros(n, dtype=np.float64)
    ns_all = np.zeros(n, dtype=np.int64)
    valid = np.ones(n, dtype=bool)

    for c in range(n_classes):
        mask = s_codes == c
        ns = int(np.sum(mask))
        ns_all[mask] = ns
        if ns <= k_nn:
            valid[mask] = False
            continue
        zc = z_arr[mask]
        dists, _ = cKDTree(zc).query(zc, k=k_nn + 1, p=np.inf, workers=n_workers)
        d_all[mask] = dists[:, -1]

    if not np.any(valid):
        return 0.0

    m_incl = tree_all.query_ball_point(
        z_arr[valid], r=d_all[valid], p=np.inf, return_length=True, workers=n_workers
    )
    m_excl = np.maximum(m_incl - 1, 1)
    mi = digamma(n) - np.mean(digamma(ns_all[valid])) + digamma(k_nn) - np.mean(digamma(m_excl))
    return float(mi)


def transfer_entropy_ross(
    source_discrete: np.ndarray,
    target_continuous: np.ndarray,
    k: int = 1,
    l: int = 1,
    delay: int = 1,
    k_nn: int = 4,
    noise: float = 1e-8,
    rng: np.random.Generator | None = None,
    n_workers: int = 1,
) -> float:
    """
    Discrete-to-continuous Transfer Entropy TE(S -> Y) via chain rule + Ross (2014):
        I(S_past; Y_t | Y_past) = I(S_past; (Y_t, Y_past)) - I(S_past; Y_past).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    s_past, t_present, t_past = _embed_te(source_discrete, target_continuous, k=k, l=l, delay=delay)
    _, s_codes = np.unique(s_past.astype(np.int64), axis=0, return_inverse=True)

    y_joint = _standardize_and_jitter(np.hstack([t_present, t_past]), noise, rng)
    y_cond = _standardize_and_jitter(t_past, noise, rng)

    mi_joint = mi_ross(
        s_codes, y_joint, k_nn=k_nn, noise=0.0, rng=rng, _z_arr=y_joint, n_workers=n_workers
    )
    mi_cond = mi_ross(
        s_codes, y_cond, k_nn=k_nn, noise=0.0, rng=rng, _z_arr=y_cond, n_workers=n_workers
    )
    return float(mi_joint - mi_cond)


def transfer_entropy_c2d_ross(
    source_continuous: np.ndarray,
    target_discrete: np.ndarray,
    k: int = 1,
    l: int = 1,
    delay: int = 1,
    k_nn: int = 4,
    noise: float = 1e-8,
    rng: np.random.Generator | None = None,
    n_workers: int = 1,
) -> float:
    """
    Continuous-to-discrete Transfer Entropy TE(X -> Y) via chain rule + Ross (2014):
        I(X_past; Y_t | Y_past) = I(X_past; (Y_t, Y_past)) - I(X_past; Y_past).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    s_past, t_present, t_past = _embed_te(source_continuous, target_discrete, k=k, l=l, delay=delay)
    _, y_joint_codes = np.unique(
        np.hstack([t_present, t_past]).astype(np.int64), axis=0, return_inverse=True
    )
    _, y_past_codes = np.unique(t_past.astype(np.int64), axis=0, return_inverse=True)

    x_arr = _standardize_and_jitter(s_past, noise, rng)
    tree_x = cKDTree(x_arr)

    mi_joint = mi_ross(
        y_joint_codes, x_arr, k_nn=k_nn, noise=0.0, rng=rng, _tree_all=tree_x, _z_arr=x_arr, n_workers=n_workers
    )
    mi_cond = mi_ross(
        y_past_codes, x_arr, k_nn=k_nn, noise=0.0, rng=rng, _tree_all=tree_x, _z_arr=x_arr, n_workers=n_workers
    )
    return float(mi_joint - mi_cond)


def surrogate_te_test(
    source: np.ndarray,
    target: np.ndarray,
    estimator: str = "ksg",
    n_surrogates: int = 20,
    seed: int = 42,
    **kwargs,
) -> dict[str, float]:
    """
    Compute Transfer Entropy alongside time-shuffled source surrogates.

    Shuffling `source` preserves its marginal distribution while destroying
    temporal causation, giving an empirical null baseline for finite-sample bias.
    """
    rng = np.random.default_rng(seed)

    # Fast cached path for discrete->continuous Ross surrogates (target trees are invariant)
    if estimator == "ross":
        k = kwargs.get("k", 1)
        l = kwargs.get("l", 1)
        delay = kwargs.get("delay", 1)
        k_nn = kwargs.get("k_nn", 4)
        noise = kwargs.get("noise", 1e-8)
        n_workers = kwargs.get("n_workers", 1)

        s_past, t_present, t_past = _embed_te(source, target, k=k, l=l, delay=delay)
        y_joint = _standardize_and_jitter(np.hstack([t_present, t_past]), noise, rng)
        y_cond = _standardize_and_jitter(t_past, noise, rng)
        tree_joint = cKDTree(y_joint)
        tree_cond = cKDTree(y_cond)

        def _ross_cached(s_mat: np.ndarray) -> float:
            _, s_codes = np.unique(s_mat.astype(np.int64), axis=0, return_inverse=True)
            mi_j = mi_ross(
                s_codes, y_joint, k_nn=k_nn, noise=0.0, rng=rng,
                _tree_all=tree_joint, _z_arr=y_joint, n_workers=n_workers,
            )
            mi_c = mi_ross(
                s_codes, y_cond, k_nn=k_nn, noise=0.0, rng=rng,
                _tree_all=tree_cond, _z_arr=y_cond, n_workers=n_workers,
            )
            return float(mi_j - mi_c)

        observed = _ross_cached(s_past)
        surr_vals = np.empty(n_surrogates, dtype=np.float64)
        src = np.asarray(source)
        for i in range(n_surrogates):
            perm = rng.permutation(src)
            sp_perm, _, _ = _embed_te(perm, target, k=k, l=l, delay=delay)
            surr_vals[i] = _ross_cached(sp_perm)
    else:
        if estimator == "ksg":
            te_fn = transfer_entropy_ksg
        elif estimator == "c2d_ross":
            te_fn = transfer_entropy_c2d_ross
        elif estimator == "discrete":
            te_fn = transfer_entropy_discrete
        else:
            te_fn = transfer_entropy_binned

        if estimator in ("ksg", "c2d_ross"):
            observed = te_fn(source, target, rng=rng, **kwargs)
        else:
            observed = te_fn(source, target, **kwargs)

        surr_vals = np.empty(n_surrogates, dtype=np.float64)
        src = np.asarray(source)
        for i in range(n_surrogates):
            perm = rng.permutation(src)
            if estimator in ("ksg", "c2d_ross"):
                surr_vals[i] = te_fn(perm, target, rng=rng, **kwargs)
            else:
                surr_vals[i] = te_fn(perm, target, **kwargs)

    surr_mean = float(np.mean(surr_vals))
    surr_std = float(np.std(surr_vals, ddof=1)) if n_surrogates > 1 else 0.0
    te_excess = float(observed - surr_mean)
    z_score = float(te_excess / surr_std) if surr_std > 1e-12 else 0.0
    p_value = float((np.sum(surr_vals >= observed) + 1) / (n_surrogates + 1))

    return {
        "te": float(observed),
        "surr_mean": surr_mean,
        "surr_std": surr_std,
        "te_excess": te_excess,
        "z_score": z_score,
        "p_value": p_value,
    }


def compute_acf_lag(x: np.ndarray, lag: int = 1) -> float:
    """Compute sample autocorrelation at a specified lag."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= lag:
        return 0.0
    xc = x - np.mean(x)
    var = np.var(xc)
    if var <= 1e-15:
        return 0.0
    return float(np.mean(xc[:-lag] * xc[lag:]) / var)


def integrated_autocorr_time(x: np.ndarray, max_lag: int = 150) -> float:
    """
    Estimate integrated autocorrelation time tau_int = 1 + 2 * sum_{k=1..K} rho(k),
    truncated at the first non-positive autocorrelation (initial positive sequence).
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 10:
        return 1.0
    xc = x - np.mean(x)
    var = float(np.var(xc))
    if var <= 1e-15:
        return 1.0

    # FFT-based autocorrelation for fast lag computation
    fft_len = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(xc, n=fft_len)
    acf = np.fft.irfft(f * np.conjugate(f), n=fft_len)[:n]
    acf = acf / (var * np.arange(n, 0, -1))

    tau = 1.0
    limit = min(max_lag, n // 3)
    for lag in range(1, limit):
        if acf[lag] <= 0.0:
            break
        tau += 2.0 * float(acf[lag])
    return float(tau)


def compute_market_observables(
    actions: np.ndarray,
    returns: np.ndarray,
    edges: np.ndarray | None = None,
    n_sample_agents: int = 12,
    n_sample_pairs: int = 30,
    n_surrogates: int = 10,
    n_workers: int = 1,
    compute_macro_to_agent: bool = True,
    seed: int = 42,
) -> dict[str, float]:
    """
    Compute statistical-physics, Critical Slowing Down, and information-theoretic
    observables from a market simulation run.

    Args:
        actions: Shape (n_agents, n_steps), agent directions in {-1, 0, +1}.
        returns: Shape (n_steps,), price returns.
        edges: Optional (n_edges, 2) array of directed interaction edges (src, dst).
               When provided, pairwise agent MI/TE is sampled along edges.
        n_sample_agents: Number of agents to sample for micro/macro TE/MI.
        n_sample_pairs: Number of agent pairs/edges for pairwise TE/MI.
        n_surrogates: Surrogates per sampled series for null-bias subtraction.
        n_workers: SciPy KD-tree worker threads (use 1 inside multiprocessing pools).
        seed: RNG seed for subsampling and KSG jitter.
    """
    rng = np.random.default_rng(seed)
    n_agents, n_steps = actions.shape
    ret = np.asarray(returns[:n_steps], dtype=np.float64)
    finite_mask = np.isfinite(ret)
    ret_clean = ret[finite_mask]

    # Macro order parameter m(t) = (1/N) * sum_i a_i(t) & CSD metrics
    mean_action = np.mean(actions, axis=0)
    m_abs = np.abs(mean_action)
    m_abs_mean = float(np.mean(m_abs))
    m_std = float(np.std(mean_action))
    m2 = float(np.mean(mean_action**2))
    m4 = float(np.mean(mean_action**4))
    binder_u4 = float(1.0 - m4 / (3.0 * m2 * m2)) if m2 > 1e-12 else 0.0
    susceptibility = float(n_agents * np.var(mean_action))
    susceptibility_conn = float(n_agents * np.var(m_abs))
    m_acf1 = compute_acf_lag(mean_action, lag=1)
    m_tau_int = integrated_autocorr_time(mean_action, max_lag=150)

    kurt = float(kurtosis(ret_clean)) if len(ret_clean) > 10 else float("nan")
    ret_std = float(np.std(ret_clean)) if len(ret_clean) > 1 else float("nan")
    abs_acf_1 = compute_acf_lag(np.abs(ret_clean), lag=1)
    ret_acf_1 = compute_acf_lag(ret_clean, lag=1)

    # Sample agents evenly across indices (covers Noise, Momentum, MarketMaker)
    agent_idx = np.linspace(0, n_agents - 1, min(n_sample_agents, n_agents), dtype=int)

    te_a2r_raw = []
    te_a2r_excess = []
    mi_a2r = []
    te_m2a_raw = []
    te_m2a_excess = []
    for idx in agent_idx:
        a_series = actions[idx]
        res = surrogate_te_test(
            a_series,
            ret,
            estimator="ross",
            n_surrogates=n_surrogates,
            seed=int(rng.integers(0, 2**31)),
            k=1,
            l=1,
            delay=1,
            k_nn=4,
            n_workers=n_workers,
        )
        te_a2r_raw.append(res["te"])
        te_a2r_excess.append(res["te_excess"])
        mi_a2r.append(mi_ross(a_series, ret, k_nn=4, rng=rng, n_workers=n_workers))

        if compute_macro_to_agent:
            res_m2a = surrogate_te_test(
                mean_action,
                a_series,
                estimator="c2d_ross",
                n_surrogates=n_surrogates,
                seed=int(rng.integers(0, 2**31)),
                k=1,
                l=1,
                delay=1,
                k_nn=4,
                n_workers=n_workers,
            )
            te_m2a_raw.append(res_m2a["te"])
            te_m2a_excess.append(res_m2a["te_excess"])

    # Pairwise Agent <-> Agent instantaneous MI and lagged TE (exact discrete)
    pair_mi = []
    pair_te_raw = []
    pair_te_excess = []
    if edges is not None and len(edges) > 0:
        edge_idx = rng.choice(len(edges), size=min(n_sample_pairs, len(edges)), replace=False)
        pairs = edges[edge_idx]
    else:
        pairs = [rng.choice(n_agents, size=2, replace=False) for _ in range(n_sample_pairs)]

    for i, j in pairs:
        ai = actions[int(i)]
        aj = actions[int(j)]
        pair_mi.append(mi_discrete(ai, aj))
        res_p = surrogate_te_test(
            ai,
            aj,
            estimator="discrete",
            n_surrogates=n_surrogates,
            seed=int(rng.integers(0, 2**31)),
            k=1,
            l=1,
            delay=1,
        )
        pair_te_raw.append(res_p["te"])
        pair_te_excess.append(res_p["te_excess"])

    return {
        "m_abs_mean": m_abs_mean,
        "m_std": m_std,
        "binder_u4": binder_u4,
        "susceptibility": susceptibility,
        "susceptibility_conn": susceptibility_conn,
        "m_acf1": m_acf1,
        "m_tau_int": m_tau_int,
        "kurtosis": kurt,
        "return_std": ret_std,
        "abs_return_acf1": abs_acf_1,
        "return_acf1": ret_acf_1,
        "te_agent_to_return": float(np.mean(te_a2r_raw)),
        "te_agent_to_return_excess": float(np.mean(te_a2r_excess)),
        "mi_agent_to_return": float(np.mean(mi_a2r)),
        "te_macro_to_agent": float(np.mean(te_m2a_raw)) if te_m2a_raw else float("nan"),
        "te_macro_to_agent_excess": float(np.mean(te_m2a_excess)) if te_m2a_excess else float("nan"),
        "mi_agent_pairwise": float(np.mean(pair_mi)),
        "te_agent_pairwise": float(np.mean(pair_te_raw)),
        "te_agent_pairwise_excess": float(np.mean(pair_te_excess)),
    }
