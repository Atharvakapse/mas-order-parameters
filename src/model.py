"""
model.py — MarketModel supporting temporally coupled kinetic herding
(default) and the memoryless Cont-Bouchaud static percolation baseline.

Modes:
  - "kinetic" (default):
      Agents sit on a sparse Erdős–Rényi interaction graph G(N, z) of average
      degree z. At each step t:
        1. All agents run their individual strategy rules (NoiseTrader,
           MomentumTrader, MarketMaker) reading price_history up to t-1.
        2. Each agent experiences a local field:
               h_i(t) = J * m_local_i(t-1) + alpha * s_i(t)
           where J = `herding` is the social coupling strength and
           m_local_i(t-1) is the mean action of i's graph neighbors at t-1.
        3. Action a_i(t) ∈ {-1, 0, +1} is sampled from the ternary Boltzmann
           distribution P(±1) ∝ exp(±beta * h_i), P(0) ∝ exp(-mu).
        4. Log-return = (price_impact / sqrt(N)) * sum_i a_i(t).

      This yields a genuine Markovian interacting multi-agent dynamical system
      with a critical coupling J_c, volatility clustering, fat tails,
      critical slowing down, and non-trivial Transfer Entropy.

  - "static_percolation":
      Original memoryless Cont-Bouchaud (2000) bond percolation benchmark
      (clusters redrawn i.i.d. each step with bond probability `herding`).
"""

from __future__ import annotations

from mesa import Model
from mesa.datacollection import DataCollector
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .agents import MarketMaker, MomentumTrader, NoiseTrader


class MarketModel(Model):
    """Agent-based financial market with tunable herding coupling."""

    def __init__(
        self,
        n_noise: int = 60,
        n_momentum: int = 25,
        n_market_maker: int = 15,
        herding: float = 0.0,
        mode: str = "kinetic",
        avg_degree: float = 8.0,
        beta: float = 1.0,
        strategy_weight: float = 1.0,
        inactivity_bias: float = 0.0,
        cluster_activity: float = 0.05,
        price_impact: float = 0.005,
        initial_price: float = 100.0,
        seed: int | None = None,
    ):
        """
        Args:
            n_noise: Number of noise traders.
            n_momentum: Number of momentum traders.
            n_market_maker: Number of market makers.
            herding: Control parameter. In "kinetic" mode, social coupling J >= 0.
                     In "static_percolation" mode, bond probability p ∈ [0, 1].
            mode: "kinetic" (temporally coupled) or "static_percolation".
            avg_degree: Average degree z of interaction graph in kinetic mode.
            beta: Inverse temperature for Boltzmann action selection.
            strategy_weight: Weight alpha on agent's own strategy signal s_i(t).
            inactivity_bias: Bias mu in exp(-mu) for the hold (0) state.
            cluster_activity: Cluster activation rate (static_percolation only).
            price_impact: Scaling factor lambda for price impact.
            initial_price: Starting & fundamental anchor price.
            seed: Random seed for reproducibility.
        """
        super().__init__(rng=seed)
        self.n_total = n_noise + n_momentum + n_market_maker
        self.herding = float(herding)
        self.mode = mode
        self.avg_degree = float(avg_degree)
        self.beta = float(beta)
        self.strategy_weight = float(strategy_weight)
        self.inactivity_bias = float(inactivity_bias)
        self.cluster_activity = float(cluster_activity)
        self.price_impact = float(price_impact)
        self.initial_price = float(initial_price)
        self.current_price = float(initial_price)

        self.np_rng = np.random.default_rng(seed)
        self.price_history = [float(initial_price)]
        self.return_history: list[float] = []
        self.excess_demand_history: list[float] = []

        # Create agents (Mesa 3.5: auto-registered on creation)
        self.agents_ordered = []
        self.agent_action_series: dict[int, list[int]] = {}
        for cls, count in [
            (NoiseTrader, n_noise),
            (MomentumTrader, n_momentum),
            (MarketMaker, n_market_maker),
        ]:
            for _ in range(count):
                agent = cls(self)
                self.agents_ordered.append(agent)
                self.agent_action_series[agent.unique_id] = []

        # Build sparse interaction graph for kinetic mode
        self.adj_norm, self.edge_list = self._build_interaction_graph()
        self.prev_actions = np.zeros(self.n_total, dtype=np.float64)

        self.datacollector = DataCollector(
            model_reporters={
                "Price": lambda m: m.current_price,
                "Return": lambda m: m.return_history[-1] if m.return_history else 0.0,
                "ExcessDemand": lambda m: m.excess_demand_history[-1] if m.excess_demand_history else 0.0,
                "AbsReturn": lambda m: abs(m.return_history[-1]) if m.return_history else 0.0,
            }
        )

    def _build_interaction_graph(self) -> tuple[csr_matrix, np.ndarray]:
        """Build symmetric Erdős–Rényi graph of average degree `avg_degree`."""
        n = self.n_total
        if n <= 1:
            return csr_matrix((n, n), dtype=np.float64), np.empty((0, 2), dtype=np.int64)

        p = min(1.0, self.avg_degree / (n - 1))
        rows, cols = np.triu_indices(n, k=1)
        mask = self.np_rng.random(len(rows)) < p
        r = rows[mask]
        c = cols[mask]

        # Track degree to guarantee no completely isolated nodes
        deg = np.zeros(n, dtype=np.int64)
        np.add.at(deg, r, 1)
        np.add.at(deg, c, 1)
        extra_r, extra_c = [], []
        for i in np.where(deg == 0)[0]:
            j = int(self.np_rng.integers(0, n - 1))
            if j >= i:
                j += 1
            extra_r.append(i)
            extra_c.append(j)
            deg[i] += 1
            deg[j] += 1

        if extra_r:
            r = np.concatenate([r, np.array(extra_r, dtype=r.dtype)])
            c = np.concatenate([c, np.array(extra_c, dtype=c.dtype)])

        row_idx = np.concatenate([r, c])
        col_idx = np.concatenate([c, r])
        edges = np.column_stack([row_idx, col_idx])

        # Row-normalized weights 1 / deg(i)
        weights = 1.0 / np.maximum(deg[row_idx], 1)
        adj_norm = csr_matrix((weights, (row_idx, col_idx)), shape=(n, n))
        return adj_norm, edges

    def _step_kinetic(self) -> float:
        """Temporally coupled kinetic herding + heterogeneous strategies."""
        # 1. All agents compute intrinsic strategy signal s_i(t) from price_history
        self.agents.shuffle_do("step")
        signals = np.array(
            [a.direction * a.volume for a in self.agents_ordered],
            dtype=np.float64,
        )

        # 2. Local social field from neighbors' previous-step actions
        m_local = self.adj_norm @ self.prev_actions
        h = self.herding * m_local + self.strategy_weight * signals

        # 3. Ternary Boltzmann probabilities for {-1, 0, +1} (numerically stable)
        pos_logit = self.beta * h
        neg_logit = -self.beta * h
        hold_logit = np.full(self.n_total, -self.inactivity_bias, dtype=np.float64)

        max_logit = np.maximum(np.maximum(pos_logit, neg_logit), hold_logit)
        w_pos = np.exp(pos_logit - max_logit)
        w_neg = np.exp(neg_logit - max_logit)
        w_hold = np.exp(hold_logit - max_logit)
        z = w_neg + w_hold + w_pos

        p_neg = w_neg / z
        p_hold = w_hold / z

        u = self.np_rng.random(self.n_total)
        actions = np.where(u < p_neg, -1, np.where(u < p_neg + p_hold, 0, 1))

        for agent, act in zip(self.agents_ordered, actions):
            agent.direction = int(act)
            agent.volume = 1.0 if act != 0 else 0.0

        self.prev_actions = actions.astype(np.float64)
        return float(np.sum(actions))

    def _step_static_percolation(self) -> float:
        """Original memoryless Cont-Bouchaud bond percolation baseline."""
        agents_list = self.agents_ordered
        n = len(agents_list)

        if self.herding <= 0:
            self.agents.shuffle_do("step")
            return float(sum(a.direction * a.volume for a in agents_list))

        n_pairs = n * (n - 1) // 2
        bonds = self.np_rng.random(n_pairs) < self.herding
        rows, cols = np.triu_indices(n, k=1)
        active_bonds = bonds.nonzero()[0]

        if len(active_bonds) == 0:
            self.agents.shuffle_do("step")
            return float(sum(a.direction * a.volume for a in agents_list))

        r = rows[active_bonds]
        c = cols[active_bonds]
        data = np.ones(len(r) * 2, dtype=bool)
        adj = csr_matrix(
            (data, (np.concatenate([r, c]), np.concatenate([c, r]))),
            shape=(n, n),
        )
        n_components, labels = connected_components(adj, directed=False)

        excess_demand = 0.0
        for cluster_id in range(n_components):
            member_indices = np.where(labels == cluster_id)[0]
            cluster_size = len(member_indices)
            if self.np_rng.random() < self.cluster_activity:
                direction = int(self.np_rng.choice([-1, 1]))
                excess_demand += direction * cluster_size
                for idx in member_indices:
                    agents_list[idx].direction = direction
                    agents_list[idx].volume = 1.0
            else:
                for idx in member_indices:
                    agents_list[idx].direction = 0
                    agents_list[idx].volume = 0.0

        return excess_demand

    def step(self):
        """Execute one simulation step."""
        if self.mode == "kinetic":
            excess_demand = self._step_kinetic()
        elif self.mode == "static_percolation":
            excess_demand = self._step_static_percolation()
        else:
            raise ValueError(f"Unknown mode: {self.mode!r}")

        for agent in self.agents_ordered:
            self.agent_action_series[agent.unique_id].append(agent.direction)

        log_return = (self.price_impact / np.sqrt(self.n_total)) * excess_demand
        log_return = float(np.clip(log_return, -0.15, 0.15))
        new_price = self.current_price * np.exp(log_return)
        ret = (new_price - self.current_price) / self.current_price

        self.current_price = float(new_price)
        self.price_history.append(self.current_price)
        self.return_history.append(float(ret))
        self.excess_demand_history.append(float(excess_demand))

        self.datacollector.collect(self)

    def inject_shock(
        self,
        magnitude: float = 5.0,
        agent_frac: float = 0.35,
        direction: int | None = None,
    ) -> dict[str, float]:
        """
        Inject an external perturbation for Critical Slowing Down (CSD) analysis.

        Perturbs both `current_price` and `agent_frac` of `prev_actions` so that
        collective network relaxation time reflects social coupling recovery.
        If `direction` is None, perturbs opposite to the current order imbalance
        (or -1 when near zero) to stay within the basin in ordered regimes.
        """
        m_pre = float(np.mean(self.prev_actions)) if self.n_total > 0 else 0.0
        if direction is None:
            shock_dir = -1.0 if m_pre >= -0.05 else 1.0
        else:
            shock_dir = float(np.sign(direction))

        n_flip = max(1, int(round(agent_frac * self.n_total)))
        flip_idx = self.np_rng.choice(self.n_total, size=min(n_flip, self.n_total), replace=False)
        self.prev_actions[flip_idx] = shock_dir
        m_post = float(np.mean(self.prev_actions))

        if self.return_history:
            window = self.return_history[-100:]
            std = float(np.std(window))
            price_shock = shock_dir * magnitude * max(std, 0.002)
        else:
            price_shock = shock_dir * magnitude * 0.01
        price_shock = float(np.clip(price_shock, -0.25, 0.25))

        self.current_price = float(self.current_price * np.exp(price_shock))
        self.price_history[-1] = self.current_price
        return {
            "m_pre": m_pre,
            "m_post": m_post,
            "shock_dir": shock_dir,
            "price_shock": price_shock,
        }

    def get_agent_actions_array(self) -> np.ndarray:
        """Return agent actions as a (n_agents × n_steps) numpy array."""
        series = [self.agent_action_series[a.unique_id] for a in self.agents_ordered]
        min_len = min(len(s) for s in series) if series else 0
        if min_len == 0:
            return np.array([])
        return np.array([s[:min_len] for s in series])

    def get_price_returns(self) -> np.ndarray:
        """Return array of price returns."""
        return np.array(self.return_history)
