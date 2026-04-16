"""
Supply Chain Procurement Environment (v2)
==========================================
A custom Gymnasium environment simulating a single-product inventory system
over discrete daily timesteps. The agent must decide WHEN and HOW MUCH to
order under stochastic demand and variable supplier pricing.

v2 improvements over v1:
- 10D observation space with inventory position, days-of-supply, seasonal phase
- Reward shaping with urgency penalty and sweet-spot bonus
- Consecutive stockout escalation
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


ACTION_WAIT = 0
ACTION_ORDER_SMALL = 1       # ~250 units (covers ~5 days of demand)
ACTION_ORDER_MEDIUM = 2      # ~500 units (covers ~10 days)
ACTION_ORDER_LARGE = 3       # ~1000 units (covers ~20 days)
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
    Observation space (10D continuous):
        0: inventory_level       - stock on hand / max_capacity
        1: inventory_position    - (stock + in_transit) / max_capacity
        2: days_of_supply        - stock / avg_demand, normalized
        3: in_transit_qty        - units in transit / max_capacity
        4: demand_trend          - rolling 7-day avg demand (normalized)
        5: supplier_price_index  - current price level (0-1)
        6: days_until_delivery   - countdown to next delivery (normalized)
        7: seasonal_sin          - sin(2*pi*day/30) for demand cycle phase
        8: seasonal_cos          - cos(2*pi*day/30) for demand cycle phase
        9: pending_order_ratio   - pending_orders / max_pending

    Action space (Discrete, 5):
        0: WAIT, 1: ORDER_SMALL, 2: ORDER_MEDIUM, 3: ORDER_LARGE, 4: EXPEDITE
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
        max_pending_orders: int = 3,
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
        self.max_pending_orders = max_pending_orders

        self.action_space = spaces.Discrete(5)

        # 10D observation: all features normalized roughly to [-1, 1] or [0, 1]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(10,), dtype=np.float32,
        )

        self.inventory = 0.0
        self.day = 0
        self.days_since_last_order = 0
        self.pending_orders = []
        self.supplier_price_index = 0.5
        self.demand_history = []
        self.consecutive_stockout_days = 0

        self.total_stockout_days = 0
        self.total_demand = 0
        self.total_unmet_demand = 0
        self.total_orders_placed = 0
        self.total_cost = 0.0

    def _get_demand(self) -> int:
        """Demand ~ Poisson(lambda_t) with sinusoidal seasonality (30-day cycle)."""
        seasonal_factor = self.seasonality_amplitude * np.sin(
            2 * np.pi * self.day / 30.0
        )
        lambda_t = max(1.0, self.base_demand_lambda + seasonal_factor)
        return int(self.np_random.poisson(lambda_t))

    def _update_price_index(self):
        """Ornstein-Uhlenbeck mean-reverting price dynamics."""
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
        avg_demand = (
            np.mean(self.demand_history[-7:]) if self.demand_history else self.base_demand_lambda
        )
        days_of_supply = self.inventory / max(avg_demand, 1.0)
        days_until = max(0, self.next_delivery_day - self.day) if self.pending_orders else 0
        phase = 2 * np.pi * self.day / 30.0

        return np.array([
            np.clip(self.inventory / self.max_capacity, 0, 1),                     # inventory_level
            np.clip((self.inventory + self.in_transit_qty) / self.max_capacity, 0, 1),  # inventory_position
            np.clip(days_of_supply / 20.0, 0, 1),                                 # days_of_supply (20d = safe)
            np.clip(self.in_transit_qty / self.max_capacity, 0, 1),                # in_transit_qty
            np.clip(avg_demand / (self.base_demand_lambda * 2), 0, 1),             # demand_trend
            self.supplier_price_index,                                              # price_index
            np.clip(days_until / 10.0, 0, 1),                                     # days_until_delivery
            np.sin(phase),                                                          # seasonal_sin
            np.cos(phase),                                                          # seasonal_cos
            len(self.pending_orders) / self.max_pending_orders,                    # pending_order_ratio
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.inventory = float(self.np_random.integers(400, 800))
        self.day = 0
        self.days_since_last_order = 0
        self.pending_orders = []
        self.supplier_price_index = 0.5
        self.demand_history = [self.base_demand_lambda] * 7
        self.consecutive_stockout_days = 0

        self.total_stockout_days = 0
        self.total_demand = 0
        self.total_unmet_demand = 0
        self.total_orders_placed = 0
        self.total_cost = 0.0

        return self._get_obs(), self._get_info()

    def _get_info(self) -> dict:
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
            self.consecutive_stockout_days += 1
        else:
            self.consecutive_stockout_days = 0

        # --- 3. Calculate costs ---
        holding_cost = self.holding_cost_per_unit * max(self.inventory, 0)

        # Escalating stockout penalty: consecutive stockouts get progressively worse.
        # Day 1 of stockout = 1x, Day 2 = 1.5x, Day 3 = 2x, etc.
        escalation = 1.0 + 0.5 * max(0, self.consecutive_stockout_days - 1)
        stockout_penalty = self.stockout_penalty_per_unit * unmet * escalation

        order_cost = 0.0

        # --- 4. Process ordering action ---
        qty = ORDER_QUANTITIES[action]
        if qty > 0 and len(self.pending_orders) < self.max_pending_orders:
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
        elif qty > 0 and len(self.pending_orders) >= self.max_pending_orders:
            pass

        # --- 5. Compute reward ---
        step_cost = holding_cost + stockout_penalty + order_cost
        self.total_cost += step_cost

        reward = -step_cost * self.reward_scale

        # --- 6. Advance day ---
        self.day += 1
        self.days_since_last_order += 1
        self._update_price_index()

        terminated = self.day >= self.episode_length
        truncated = False

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def get_state_summary(self) -> dict:
        """Rich state summary for the LLM orchestrator."""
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
