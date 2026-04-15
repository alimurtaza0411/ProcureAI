"""
Simulated Supply Chain Data
============================
Provides simulated supplier, inventory, and demand data that backs the MCP tools.
In production, these would connect to real databases and APIs.

Each supplier has a distinct profile creating meaningful trade-offs:
- ReliaCorp:    premium pricing, fast & reliable  (the "safe" choice)
- BudgetSupply: low cost, slow & unreliable       (the "risky savings" choice)
- FlexiSource:  mid-range, variable performance    (the "balanced" choice)
"""

import random
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Supplier:
    supplier_id: str
    name: str
    base_unit_price: float
    lead_time_days: int
    lead_time_variability: int
    reliability_score: float     # 0-1, probability of on-time delivery
    min_order_qty: int
    bulk_discount_threshold: int
    bulk_discount_pct: float

    def get_quote(self, quantity: int, price_index: float = 0.5) -> dict:
        """Generate a stochastic quote based on current market conditions."""
        price_noise = random.uniform(-0.05, 0.05)
        market_adjustment = 0.8 + 0.4 * price_index
        unit_price = round(
            self.base_unit_price * market_adjustment * (1 + price_noise), 2
        )

        if quantity >= self.bulk_discount_threshold:
            unit_price = round(unit_price * (1 - self.bulk_discount_pct), 2)

        actual_lead = self.lead_time_days + random.randint(
            -self.lead_time_variability, self.lead_time_variability
        )
        actual_lead = max(1, actual_lead)

        return {
            "supplier_id": self.supplier_id,
            "supplier_name": self.name,
            "unit_price": unit_price,
            "lead_time_days": actual_lead,
            "reliability_score": round(
                self.reliability_score + random.uniform(-0.02, 0.02), 3
            ),
            "min_order_qty": self.min_order_qty,
            "bulk_discount_applied": quantity >= self.bulk_discount_threshold,
            "total_cost": round(unit_price * quantity, 2),
        }


# --- The three suppliers ---
SUPPLIERS = {
    "SUP-001": Supplier(
        supplier_id="SUP-001",
        name="ReliaCorp",
        base_unit_price=3.50,
        lead_time_days=3,
        lead_time_variability=1,
        reliability_score=0.98,
        min_order_qty=50,
        bulk_discount_threshold=500,
        bulk_discount_pct=0.05,
    ),
    "SUP-002": Supplier(
        supplier_id="SUP-002",
        name="BudgetSupply",
        base_unit_price=1.80,
        lead_time_days=8,
        lead_time_variability=3,
        reliability_score=0.82,
        min_order_qty=100,
        bulk_discount_threshold=1000,
        bulk_discount_pct=0.10,
    ),
    "SUP-003": Supplier(
        supplier_id="SUP-003",
        name="FlexiSource",
        base_unit_price=2.50,
        lead_time_days=5,
        lead_time_variability=2,
        reliability_score=0.91,
        min_order_qty=25,
        bulk_discount_threshold=300,
        bulk_discount_pct=0.07,
    ),
}


@dataclass
class InventoryRecord:
    item_id: str
    item_name: str
    current_stock: int
    max_capacity: int
    reorder_point: int
    holding_cost_per_unit: float
    unit_of_measure: str = "units"

    @property
    def days_of_supply(self) -> float:
        avg_demand = 50.0  # Will be updated dynamically
        return round(self.current_stock / max(avg_demand, 1), 1)


# Default inventory for the demo
INVENTORY_DB: Dict[str, InventoryRecord] = {
    "ITEM-001": InventoryRecord(
        item_id="ITEM-001",
        item_name="Industrial Bearings (SKU-4490)",
        current_stock=500,
        max_capacity=2000,
        reorder_point=300,
        holding_cost_per_unit=0.50,
    ),
}


@dataclass
class OrderRecord:
    order_id: str
    supplier_id: str
    item_id: str
    quantity: int
    unit_price: float
    total_cost: float
    estimated_delivery_days: int
    status: str = "confirmed"


ORDER_HISTORY: List[OrderRecord] = []


def generate_demand_forecast(
    item_id: str,
    horizon_days: int,
    base_lambda: float = 50.0,
    current_day: int = 0,
) -> dict:
    """
    Generate a demand forecast using the same model as the RL environment.
    This ensures consistency between what the RL was trained on and
    what the LLM sees when making decisions.
    """
    forecast_values = []
    for d in range(horizon_days):
        day = current_day + d
        seasonal = 20.0 * np.sin(2 * np.pi * day / 30.0)
        lambda_t = max(1.0, base_lambda + seasonal)
        forecast_values.append(round(lambda_t, 1))

    expected_daily = round(np.mean(forecast_values), 1)
    total_expected = round(sum(forecast_values), 0)
    std_dev = round(np.std(forecast_values), 1)

    peak_day = int(np.argmax(forecast_values))
    trough_day = int(np.argmin(forecast_values))

    trend = "stable"
    if forecast_values[-1] > forecast_values[0] * 1.1:
        trend = "increasing"
    elif forecast_values[-1] < forecast_values[0] * 0.9:
        trend = "decreasing"

    return {
        "item_id": item_id,
        "horizon_days": horizon_days,
        "expected_daily_demand": expected_daily,
        "total_expected_demand": int(total_expected),
        "forecast_std_dev": std_dev,
        "forecast_values": forecast_values[:14],  # Cap at 14 days for readability
        "trend": trend,
        "peak_demand_day": peak_day,
        "trough_demand_day": trough_day,
        "confidence_interval_95": [
            round(expected_daily - 2 * std_dev, 1),
            round(expected_daily + 2 * std_dev, 1),
        ],
    }


def sync_inventory_from_env(env) -> None:
    """
    Synchronize the simulated inventory DB with the actual environment state.
    This bridges the RL environment and the MCP tools.
    """
    if "ITEM-001" in INVENTORY_DB:
        record = INVENTORY_DB["ITEM-001"]
        record.current_stock = int(env.inventory)
        record.max_capacity = env.max_capacity


def place_simulated_order(
    supplier_id: str, item_id: str, quantity: int, max_unit_price: float
) -> dict:
    """Execute a simulated order and record it."""
    if supplier_id not in SUPPLIERS:
        return {"error": f"Unknown supplier: {supplier_id}", "status": "rejected"}

    supplier = SUPPLIERS[supplier_id]
    if quantity < supplier.min_order_qty:
        return {
            "error": f"Below minimum order quantity ({supplier.min_order_qty})",
            "status": "rejected",
        }

    quote = supplier.get_quote(quantity)

    if quote["unit_price"] > max_unit_price:
        return {
            "error": f"Price {quote['unit_price']} exceeds max {max_unit_price}",
            "status": "rejected",
            "offered_price": quote["unit_price"],
        }

    order = OrderRecord(
        order_id=f"ORD-{uuid.uuid4().hex[:8].upper()}",
        supplier_id=supplier_id,
        item_id=item_id,
        quantity=quantity,
        unit_price=quote["unit_price"],
        total_cost=quote["total_cost"],
        estimated_delivery_days=quote["lead_time_days"],
    )
    ORDER_HISTORY.append(order)

    return {
        "order_id": order.order_id,
        "status": "confirmed",
        "supplier": supplier.name,
        "item_id": item_id,
        "quantity": quantity,
        "unit_price": order.unit_price,
        "total_cost": order.total_cost,
        "estimated_delivery_days": order.estimated_delivery_days,
        "reliability_score": quote["reliability_score"],
    }
