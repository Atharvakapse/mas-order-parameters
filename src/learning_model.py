"""
learning_model.py — AdaptiveMarketModel where agents endogenously learn
whether to herd or act independently via Boltzmann Q-learning (Multiplicative
Weights / EMA payoff updates) over realized mark-to-market returns.

At each step t:
  1. Each agent i selects posture u_i(t) ∈ {0 (Independent), 1 (Herding)} via
         P(u_i = 1) = sigmoid(beta_learn * (Q_i[1] - Q_i[0])).
  2. Individual strategies (NoiseTrader, MomentumTrader, MarketMaker) produce s_i(t).
  3. Local field combines neighbor influence (when u_i = 1) and strategy signal:
         h_i(t) = (u_i(t) * J_herd) * m_local_i(t-1) + strategy_weight * s_i(t).
  4. Action a_i(t) ∈ {-1, 0, +1} is sampled from the ternary Boltzmann law,
     determining excess demand and return r_t.
  5. At step t+1, each agent receives realized mark-to-market reward:
         R_i(t) = reward_scale * a_i(t) * r_{t+1} - risk_penalty * u_i(t) * (a_i(t)^2)
     and updates Q_i[u_i(t)] <- (1 - lr) * Q_i[u_i(t)] + lr * R_i(t).
"""

from __future__ import annotations

import numpy as np

from .model import MarketModel


class AdaptiveMarketModel(MarketModel):
    """MarketModel with online Boltzmann Q-learning over herding postures."""

    def __init__(
        self,
        n_noise: int = 60,
        n_momentum: int = 25,
        n_market_maker: int = 15,
        j_herd: float = 3.8,
        beta_learn: float = 1.0,
        learning_rate: float = 0.05,
        reward_scale: float = 100.0,
        herding_cost: float = 0.0,
        avg_degree: float = 8.0,
        beta: float = 1.0,
        strategy_weight: float = 1.0,
        inactivity_bias: float = 0.0,
        price_impact: float = 0.005,
        initial_price: float = 100.0,
        seed: int | None = None,
    ):
        super().__init__(
            n_noise=n_noise,
            n_momentum=n_momentum,
            n_market_maker=n_market_maker,
            herding=0.0,
            mode="kinetic",
            avg_degree=avg_degree,
            beta=beta,
            strategy_weight=strategy_weight,
            inactivity_bias=inactivity_bias,
            price_impact=price_impact,
            initial_price=initial_price,
            seed=seed,
        )
        self.j_herd = float(j_herd)
        self.beta_learn = float(beta_learn)
        self.learning_rate = float(learning_rate)
        self.reward_scale = float(reward_scale)
        self.herding_cost = float(herding_cost)

        # Q-values: shape (N, 2) for posture 0 (independent) and 1 (herding)
        self.q_values = np.zeros((self.n_total, 2), dtype=np.float64)
        self.prev_postures = np.zeros(self.n_total, dtype=np.int64)
        self.has_prev_step = False

        self.herding_fraction_history: list[float] = []
        self.effective_j_history: list[float] = []
        self.mean_q_diff_history: list[float] = []

    def _step_adaptive(self) -> float:
        """Select herding postures via Boltzmann Q-learning, then step market."""
        # 1. Sample herding posture u_i(t) in {0, 1}
        q_diff = np.clip(self.beta_learn * (self.q_values[:, 1] - self.q_values[:, 0]), -30.0, 30.0)
        p_herd = 1.0 / (1.0 + np.exp(-q_diff))
        postures = (self.np_rng.random(self.n_total) < p_herd).astype(np.int64)

        # 2. Compute intrinsic strategy signals s_i(t)
        self.agents.shuffle_do("step")
        signals = np.array(
            [a.direction * a.volume for a in self.agents_ordered],
            dtype=np.float64,
        )

        # 3. Local social field modulated by learned posture u_i(t)
        m_local = self.adj_norm @ self.prev_actions
        j_vec = postures.astype(np.float64) * self.j_herd
        h = j_vec * m_local + self.strategy_weight * signals

        # 4. Ternary Boltzmann action selection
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

        self._pending_postures = postures
        self._pending_actions = actions.astype(np.float64)
        return float(np.sum(actions))

    def step(self):
        """Execute one adaptive learning market step and update Q-values."""
        excess_demand = self._step_adaptive()

        for agent in self.agents_ordered:
            self.agent_action_series[agent.unique_id].append(agent.direction)

        log_return = (self.price_impact / np.sqrt(self.n_total)) * excess_demand
        log_return = float(np.clip(log_return, -0.15, 0.15))
        new_price = self.current_price * np.exp(log_return)
        ret = float((new_price - self.current_price) / self.current_price)

        self.current_price = float(new_price)
        self.price_history.append(self.current_price)
        self.return_history.append(ret)
        self.excess_demand_history.append(float(excess_demand))

        # Update Q-values for t-1 decisions using realized return r_t
        if self.has_prev_step:
            rewards = self.reward_scale * self.prev_actions * ret - self.herding_cost * self.prev_postures
            idx = np.arange(self.n_total)
            u_prev = self.prev_postures
            self.q_values[idx, u_prev] = (
                (1.0 - self.learning_rate) * self.q_values[idx, u_prev]
                + self.learning_rate * rewards
            )

        self.prev_actions = self._pending_actions
        self.prev_postures = self._pending_postures
        self.has_prev_step = True

        herd_frac = float(np.mean(self.prev_postures))
        self.herding_fraction_history.append(herd_frac)
        self.effective_j_history.append(herd_frac * self.j_herd)
        self.mean_q_diff_history.append(float(np.mean(self.q_values[:, 1] - self.q_values[:, 0])))

        self.datacollector.collect(self)
