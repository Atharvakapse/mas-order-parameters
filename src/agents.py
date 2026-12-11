"""
agents.py — Agent definitions for the market simulation.

Three agent types following the Cont-Bouchaud / ABM-finance taxonomy:
  - NoiseTrader:    Random buy/sell — provides baseline liquidity.
  - MomentumTrader: Follows recent price trend — amplifies movements.
  - MarketMaker:    Mean-reverts — provides stabilizing liquidity.

Each agent produces an ORDER at each step: (direction, volume).
  direction ∈ {-1, 0, +1}  (sell, hold, buy)
  volume    ∈ [0, max_volume]

The herding mechanism is handled at the *model* level (cluster formation),
not inside the agents themselves.  Agents decide independently; clusters
override individual decisions with the cluster's majority decision.
"""

from mesa import Agent
import numpy as np


class NoiseTrader(Agent):
    """Random trader — buys or sells with equal probability."""

    def __init__(self, model, max_volume: float = 1.0, activity: float = 0.5):
        """
        Args:
            model: Mesa model instance.
            max_volume: Maximum order size.
            activity: Probability of placing an order each step (vs. holding).
        """
        super().__init__(model)
        self.max_volume = max_volume
        self.activity = activity
        self.direction = 0  # current action: -1, 0, +1
        self.volume = 0.0

    def step(self):
        """Decide to buy, sell, or hold at random."""
        if self.random.random() < self.activity:
            self.direction = self.random.choice([-1, 1])
            self.volume = self.random.uniform(0.3, 1.0) * self.max_volume
        else:
            self.direction = 0
            self.volume = 0.0


class MomentumTrader(Agent):
    """Trend follower — buys when price is rising, sells when falling."""

    def __init__(self, model, max_volume: float = 1.0,
                 lookback: int = 5, threshold: float = 0.001,
                 activity: float = 0.7):
        """
        Args:
            model: Mesa model instance.
            max_volume: Maximum order size.
            lookback: Number of past price steps to compute trend.
            threshold: Minimum return to trigger a trade.
            activity: Probability of acting when a signal exists.
        """
        super().__init__(model)
        self.max_volume = max_volume
        self.lookback = lookback
        self.threshold = threshold
        self.activity = activity
        self.direction = 0
        self.volume = 0.0

    def step(self):
        """Follow recent price momentum."""
        prices = self.model.price_history
        if len(prices) < self.lookback + 1:
            # Not enough history — hold
            self.direction = 0
            self.volume = 0.0
            return

        # Compute return over lookback window
        recent = prices[-self.lookback:]
        past = prices[-(self.lookback + 1)]
        ret = (recent[-1] - past) / past if past != 0 else 0.0

        if abs(ret) > self.threshold and self.random.random() < self.activity:
            self.direction = 1 if ret > 0 else -1
            # Stronger signal → larger order
            self.volume = min(abs(ret) / self.threshold, 1.0) * self.max_volume
        else:
            self.direction = 0
            self.volume = 0.0


class MarketMaker(Agent):
    """Mean-reversion trader — stabilizer that trades against recent moves."""

    def __init__(self, model, max_volume: float = 2.0,
                 lookback: int = 20, threshold: float = 0.002,
                 activity: float = 0.8, fundamental_weight: float = 0.3):
        """
        Args:
            model: Mesa model instance.
            max_volume: Maximum order size (typically larger than other agents).
            lookback: Window for computing moving average / fair value.
            threshold: Minimum deviation from fair value to trade.
            activity: Probability of acting when signal exists.
            fundamental_weight: Weight on initial fundamental value vs moving average.
        """
        super().__init__(model)
        self.max_volume = max_volume
        self.lookback = lookback
        self.threshold = threshold
        self.activity = activity
        self.fundamental_weight = fundamental_weight
        self.direction = 0
        self.volume = 0.0

    def step(self):
        """Trade toward a blend of moving average and fundamental value."""
        prices = self.model.price_history
        if len(prices) < self.lookback + 1:
            self.direction = 0
            self.volume = 0.0
            return

        ma = float(np.mean(prices[-self.lookback:]))
        fundamental = getattr(self.model, "initial_price", ma)
        fair_value = (1.0 - self.fundamental_weight) * ma + self.fundamental_weight * fundamental
        current = prices[-1]
        deviation = (current - fair_value) / fair_value if fair_value != 0 else 0.0

        if abs(deviation) > self.threshold and self.random.random() < self.activity:
            # Buy when price is below fair value, sell when above
            self.direction = -1 if deviation > 0 else 1
            # Stronger deviation → larger order (uncapped softly up to 2x max_volume on big bubbles)
            self.volume = min(abs(deviation) / self.threshold, 2.0) * self.max_volume
        else:
            self.direction = 0
            self.volume = 0.0
