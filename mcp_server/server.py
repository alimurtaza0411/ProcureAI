"""
MCP Server for Supply Chain Procurement
========================================
Exposes 4 tools via the Model Context Protocol (MCP) that allow an LLM
to inspect inventory, get supplier quotes, check demand forecasts, and
place procurement orders.

The MCP server can run standalone (for integration with MCP-compatible clients)
or its tool functions can be called directly from the orchestrator.

Usage (standalone):
    python -m mcp_server.server

Usage (in-process):
    from mcp_server.server import get_inventory_status, get_supplier_quotes, ...
"""

import json
import sys
from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mcp_server.simulated_data import (
    INVENTORY_DB,
    SUPPLIERS,
    generate_demand_forecast,
    place_simulated_order,
)

mcp = FastMCP(
    "ProcureAI Supply Chain",
    instructions=(
        "Supply chain procurement tools for inventory management, "
        "supplier comparison, demand forecasting, and order placement."
    ),
)


@mcp.tool()
def get_inventory_status(item_id: str) -> str:
    """
    Get current inventory status for an item.

    Returns stock level, capacity, reorder point, holding cost,
    and estimated days of supply. Use this to assess whether
    ordering is urgent.

    Args:
        item_id: The item identifier (e.g., "ITEM-001")
    """
    if item_id not in INVENTORY_DB:
        return json.dumps({"error": f"Item {item_id} not found"})

    record = INVENTORY_DB[item_id]
    result = {
        "item_id": record.item_id,
        "item_name": record.item_name,
        "current_stock": record.current_stock,
        "max_capacity": record.max_capacity,
        "reorder_point": record.reorder_point,
        "utilization_pct": round(record.current_stock / record.max_capacity * 100, 1),
        "holding_cost_per_unit_per_day": record.holding_cost_per_unit,
        "days_of_supply_estimate": record.days_of_supply,
        "status": (
            "CRITICAL" if record.current_stock < record.reorder_point * 0.5
            else "LOW" if record.current_stock < record.reorder_point
            else "ADEQUATE" if record.current_stock < record.max_capacity * 0.6
            else "HIGH"
        ),
    }
    return json.dumps(result, indent=2)


@mcp.tool()
def get_supplier_quotes(item_id: str, quantity: int) -> str:
    """
    Get price quotes from all available suppliers for a given item and quantity.

    Returns quotes sorted by total cost. Each quote includes unit price,
    lead time, reliability score, and whether bulk discounts apply.
    Use this to compare suppliers before placing an order.

    Args:
        item_id: The item identifier (e.g., "ITEM-001")
        quantity: Number of units to quote for
    """
    if quantity <= 0:
        return json.dumps({"error": "Quantity must be positive"})

    # Get the current price index from inventory context
    price_index = 0.5  # Default; updated by orchestrator

    quotes = []
    for supplier in SUPPLIERS.values():
        quote = supplier.get_quote(quantity, price_index)
        quote["item_id"] = item_id
        quotes.append(quote)

    quotes.sort(key=lambda q: q["total_cost"])

    result = {
        "item_id": item_id,
        "requested_quantity": quantity,
        "num_suppliers": len(quotes),
        "quotes": quotes,
        "cheapest_supplier": quotes[0]["supplier_name"],
        "most_reliable_supplier": max(quotes, key=lambda q: q["reliability_score"])[
            "supplier_name"
        ],
        "fastest_supplier": min(quotes, key=lambda q: q["lead_time_days"])[
            "supplier_name"
        ],
    }
    return json.dumps(result, indent=2)


@mcp.tool()
def check_demand_forecast(item_id: str, horizon_days: int = 14) -> str:
    """
    Get demand forecast for an item over a specified time horizon.

    Returns expected daily demand, trend direction, peak/trough days,
    and confidence intervals. Use this to gauge whether current inventory
    will last and how urgently to order.

    Args:
        item_id: The item identifier (e.g., "ITEM-001")
        horizon_days: Number of days to forecast (default: 14, max: 30)
    """
    horizon_days = min(max(1, horizon_days), 30)

    forecast = generate_demand_forecast(item_id, horizon_days)
    return json.dumps(forecast, indent=2)


@mcp.tool()
def place_order(
    supplier_id: str, item_id: str, quantity: int, max_unit_price: float
) -> str:
    """
    Place a procurement order with a specific supplier.

    Validates the order against supplier minimums and price limits.
    Returns order confirmation with ID, final price, and estimated delivery.

    Args:
        supplier_id: The supplier to order from (e.g., "SUP-001")
        item_id: The item to order (e.g., "ITEM-001")
        quantity: Number of units to order
        max_unit_price: Maximum acceptable unit price (order rejected if exceeded)
    """
    result = place_simulated_order(supplier_id, item_id, quantity, max_unit_price)
    return json.dumps(result, indent=2)


# --- Direct function access for the orchestrator ---
# These bypass MCP serialization for in-process use

def call_tool(tool_name: str, arguments: dict) -> str:
    """
    Dispatch a tool call by name. This is the bridge between
    the Claude tool-use response and the MCP tool implementations.
    """
    dispatch = {
        "get_inventory_status": get_inventory_status,
        "get_supplier_quotes": get_supplier_quotes,
        "check_demand_forecast": check_demand_forecast,
        "place_order": place_order,
    }

    if tool_name not in dispatch:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    return dispatch[tool_name](**arguments)


# Tool definitions formatted for the Claude API
TOOL_DEFINITIONS = [
    {
        "name": "get_inventory_status",
        "description": (
            "Get current inventory status for an item. Returns stock level, "
            "capacity, reorder point, holding cost, and days of supply estimate."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "description": "The item identifier (e.g., 'ITEM-001')",
                }
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "get_supplier_quotes",
        "description": (
            "Get price quotes from all suppliers for a given item and quantity. "
            "Returns quotes sorted by total cost with lead times and reliability scores."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "description": "The item identifier",
                },
                "quantity": {
                    "type": "integer",
                    "description": "Number of units to get quotes for",
                },
            },
            "required": ["item_id", "quantity"],
        },
    },
    {
        "name": "check_demand_forecast",
        "description": (
            "Get demand forecast for an item. Returns expected daily demand, "
            "trend direction, peak/trough days, and confidence intervals."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "description": "The item identifier",
                },
                "horizon_days": {
                    "type": "integer",
                    "description": "Number of days to forecast (default: 14, max: 30)",
                },
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "place_order",
        "description": (
            "Place a procurement order with a supplier. Validates against "
            "supplier minimums and price limits. Returns order confirmation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "supplier_id": {
                    "type": "string",
                    "description": "Supplier ID (e.g., 'SUP-001' for ReliaCorp, 'SUP-002' for BudgetSupply, 'SUP-003' for FlexiSource)",
                },
                "item_id": {
                    "type": "string",
                    "description": "The item to order",
                },
                "quantity": {
                    "type": "integer",
                    "description": "Number of units to order",
                },
                "max_unit_price": {
                    "type": "number",
                    "description": "Maximum acceptable unit price",
                },
            },
            "required": ["supplier_id", "item_id", "quantity", "max_unit_price"],
        },
    },
]


if __name__ == "__main__":
    print("Starting ProcureAI MCP Server...")
    mcp.run()
