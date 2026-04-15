"""
Supply Chain Procurement Environment
=====================================
A custom Gymnasium environment simulating a single-product inventory system
over discrete daily timesteps. The agent must decide WHEN and HOW MUCH to
order under stochastic demand and variable supplier pricing.

Key design decisions:
- Poisson demand with sinusoidal seasonality makes the problem non-stationary,
  forcing the policy to learn adaptive behavior rather than a static rule.
- Asymmetric costs (stockout >> holding) teach the agent to be proactive
  without over-ordering.
- The supplier price index adds a market-timing dimension -- sometimes it's
  cheaper to order early.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


# Action mapping: discrete choices the RL agent can make each day
ACTION_WAIT = 0
ACTION_ORDER_SMALL = 1      # ~100 units
ACTION_ORDER_MEDIUM = 2     # ~500 units
ACTION_ORDER_LARGE = 3      # ~1000 units
ACTION_EXPEDITE = 4          # ~500 units, rush delivery at premium

ACTION_NAMES = {
    ACTION_WAIT: "WAIT",
    ACTION_ORDER_SMALL: "ORDER_SMALL",
    ACTION_ORDER_MEDIUM: "ORDER_MEDIUM",
    ACTION_ORDER_LARGE: "ORDER_LARGE",
    ACTION_EXPEDITE: "EXPEDITE",
}

ORDER_QUANTITIES = {
    ACTION_WAIT: 0,
    ACTION_ORDER_SMALL: 250,
    ACTION_ORDER_MEDIUM: 500,
    ACTION_ORDER_LARGE: 1000,
    ACTION_EXPEDITE: 500,
}


class SupplyChainEnv(gym.Env):
    """
    Observation space (6D continuous):
        0: inventory_level       - current stock on hand (normalized)
        1: days_since_last_order - cooldown signal (normalized)
        2: in_transit_qty        - units ordered but not delivered (normalized)
        3: demand_trend          - rolling 7-day average demand (normalized)
        4: supplier_price_index  - current price level (0-1 range)
        5: days_until_delivery   - countdown to next delivery (normalized)

    Action space (Discrete, 5):
        0: WAIT, 1: ORDER_SMALL, 2: ORDER_MEDIUM, 3: ORDER_LARGE, 4: EXPEDITE

    Reward:
        Negative cost per step = -(holding_cost + stockout_penalty + order_cost)
        This means the best possible reward is 0 (no costs incurred).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        max_capacity: int = 2000,
        base_demand_lambda: float = 50.0,
        seasonality_amplitude: float = 20.0,
        lead_time_mean: float = 5.0,
        lead_time_std: float = 1.5,
        holding_cost_per_unit: float = 0.5,
        stockout_penalty_per_unit: float = 10.0,
        fixed_order_cost: float = 50.0,
        per_unit_cost: float = 2.0,
        expedite_surcharge: float = 0.5,
        episode_length: int = 90,
        reward_scale: float = 0.001,
        seed: int = None,
    ):
        super().__init__()

        self.max_capacity = max_capacity
        self.base_demand_lambda = base_demand_lambda
        self.seasonality_amplitude = seasonality_amplitude
        self.lead_time_mean = lead_time_mean
        self.lead_time_std = lead_time_std
        self.holding_cost_per_unit = holding_cost_per_unit
        self.stockout_penalty_per_unit = stockout_penalty_per_unit
        self.fixed_order_cost = fixed_order_cost
        self.per_unit_cost = per_unit_cost
        self.expedite_surcharge = expedite_surcharge
        self.episode_length = episode_length
        self.reward_scale = reward_scale

        # Action: 5 discrete choices
        self.action_space = spaces.Discrete(5)

        # Observation: 6 continuous values, all normalized to roughly [0, 1]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        )

        # Internal state (set in reset())
        self.inventory = 0.0
        self.day = 0
        self.days_since_last_order = 0
        self.pending_orders = []  # list of (delivery_day, quantity)
        self.supplier_price_index = 0.5
        self.demand_history = []

        # Episode tracking for metrics
        self.total_stockout_days = 0
        self.total_demand = 0
        self.total_unmet_demand = 0
        self.total_orders_placed = 0
        self.total_cost = 0.0

    def _get_demand(self) -> int:
        """
        Demand ~ Poisson(lambda_t) where lambda_t has sinusoidal seasonality.
        The sine wave creates peaks and troughs over a ~30-day cycle,
        simulating monthly demand patterns (e.g., end-of-month spikes).
        """
        seasonal_factor = self.seasonality_amplitude * np.sin(
            2 * np.pi * self.day / 30.0
        )
        lambda_t = max(1.0, self.base_demand_lambda + seasonal_factor)
        return int(self.np_random.poisson(lambda_t))

    def _update_price_index(self):
        """
        Supplier price index follows a mean-reverting random walk (Ornstein-Uhlenbeck).
        This creates realistic price dynamics: prices fluctuate but tend to revert
        to a baseline, rewarding agents that learn to time their orders.
        """
        mean_reversion_speed = 0.1
        volatility = 0.05
        noise = self.np_random.normal(0, volatility)
        self.supplier_price_index += mean_reversion_speed * (
            0.5 - self.supplier_price_index
        ) + noise
        self.supplier_price_index = np.clip(self.supplier_price_index, 0.1, 0.9)

    @property
    def in_transit_qty(self) -> float:
        return float(sum(qty for _, qty in self.pending_orders))

    @property
    def next_delivery_day(self) -> int:
        if not self.pending_orders:
            return 0
        return min(d for d, _ in self.pending_orders)

    def _get_obs(self) -> np.ndarray:
        """Normalize all state variables to [0, 1] for stable RL training."""
        demand_trend = (
            np.mean(self.demand_history[-7:]) / (self.base_demand_lambda * 2)
            if self.demand_history
            else 0.5
        )
        days_until = max(0, self.next_delivery_day - self.day) if self.pending_orders else 0

        return np.array(
            [
                np.clip(self.inventory / self.max_capacity, 0, 1),
                np.clip(self.days_since_last_order / 30.0, 0, 1),
                np.clip(self.in_transit_qty / self.max_capacity, 0, 1),
                np.clip(demand_trend, 0, 1),
                self.supplier_price_index,
                np.clip(days_until / 10.0, 0, 1),
            ],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.inventory = float(self.np_random.integers(400, 800))
        self.day = 0
        self.days_since_last_order = 0
        self.pending_orders = []
        self.supplier_price_index = 0.5
        self.demand_history = [self.base_demand_lambda] * 7

        self.total_stockout_days = 0
        self.total_demand = 0
        self.total_unmet_demand = 0
        self.total_orders_placed = 0
        self.total_cost = 0.0

        return self._get_obs(), self._get_info()

    def _get_info(self) -> dict:
        """Return human-readable state info, useful for the LLM orchestrator."""
        return {
            "day": self.day,
            "inventory": self.inventory,
            "in_transit_qty": self.in_transit_qty,
            "pending_orders": len(self.pending_orders),
            "next_delivery_day": self.next_delivery_day,
            "supplier_price_index": round(self.supplier_price_index, 3),
            "demand_trend": round(np.mean(self.demand_history[-7:]), 1),
            "stockout_days": self.total_stockout_days,
            "total_orders": self.total_orders_placed,
        }

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action: {action}"

        # --- 1. Process incoming deliveries ---
        arrived = [(d, q) for d, q in self.pending_orders if self.day >= d]
        for _, qty_arrived in arrived:
            self.inventory += qty_arrived
        self.inventory = min(self.inventory, self.max_capacity)
        self.pending_orders = [(d, q) for d, q in self.pending_orders if self.day < d]

        # --- 2. Generate and fulfill demand ---
        demand = self._get_demand()
        self.demand_history.append(demand)
        self.total_demand += demand

        fulfilled = min(self.inventory, demand)
        unmet = demand - fulfilled
        self.inventory -= fulfilled
        self.total_unmet_demand += unmet
        if unmet > 0:
            self.total_stockout_days += 1

        # --- 3. Calculate costs ---
        holding_cost = self.holding_cost_per_unit * max(self.inventory, 0)
        stockout_penalty = self.stockout_penalty_per_unit * unmet
        order_cost = 0.0

        # --- 4. Process ordering action ---
        qty = ORDER_QUANTITIES[action]
        max_pending = 3  # Cap concurrent orders to prevent spam
        if qty > 0 and len(self.pending_orders) < max_pending:
            price_multiplier = 0.7 + 0.6 * self.supplier_price_index
            unit_cost = self.per_unit_cost * price_multiplier

            if action == ACTION_EXPEDITE:
                unit_cost *= (1 + self.expedite_surcharge)
                lead_time = max(1, int(self.np_random.normal(
                    self.lead_time_mean / 2, self.lead_time_std / 2
                )))
            else:
                lead_time = max(2, int(self.np_random.normal(
                    self.lead_time_mean, self.lead_time_std
                )))
                lead_time = min(lead_time, 10)

            order_cost = self.fixed_order_cost + unit_cost * qty
            self.pending_orders.append((self.day + lead_time, float(qty)))
            self.days_since_last_order = 0
            self.total_orders_placed += 1
        elif qty > 0 and len(self.pending_orders) >= max_pending:
            pass  # Too many orders pending -- action wasted

        # --- 5. Update environment state ---
        self.day += 1
        self.days_since_last_order += 1
        self._update_price_index()

        step_cost = holding_cost + stockout_penalty + order_cost
        self.total_cost += step_cost

        # Reward scaled to keep values in a range PPO can learn from.
        # Raw costs can be ~1000/step; scaling to ~[-1, -0.01] per step
        # prevents the value network from struggling with huge targets.
        reward = -step_cost * self.reward_scale

        terminated = self.day >= self.episode_length
        truncated = False

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def get_state_summary(self) -> dict:
        """
        Rich state summary for the LLM orchestrator.
        Goes beyond the normalized obs vector to give the LLM
        human-interpretable context for reasoning.
        """
        avg_demand = np.mean(self.demand_history[-7:]) if self.demand_history else 0
        days_of_supply = self.inventory / max(avg_demand, 1)

        return {
            "current_inventory": int(self.inventory),
            "max_capacity": self.max_capacity,
            "days_of_supply": round(days_of_supply, 1),
            "avg_daily_demand_7d": round(avg_demand, 1),
            "in_transit_quantity": int(self.in_transit_qty),
            "pending_order_count": len(self.pending_orders),
            "days_until_delivery": max(0, self.next_delivery_day - self.day) if self.pending_orders else 0,
            "supplier_price_index": round(self.supplier_price_index, 3),
            "price_level": (
                "LOW" if self.supplier_price_index < 0.35
                else "HIGH" if self.supplier_price_index > 0.65
                else "NORMAL"
            ),
            "day_in_episode": self.day,
            "days_remaining": self.episode_length - self.day,
            "stockout_days_so_far": self.total_stockout_days,
            "orders_placed_so_far": self.total_orders_placed,
        }
