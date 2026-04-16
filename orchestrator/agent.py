"""
LLM Procurement Orchestrator
==============================
Claude-based agent that receives RL policy decisions and executes them
using MCP tools. This is the "reasoning layer" that handles:
- Supplier selection (WHO to order from)
- Risk assessment (reliability vs cost trade-offs)
- Price negotiation logic (max price thresholds)
- Decision justification (logged for audit)

The key architectural insight: the RL policy decides WHEN and HOW MUCH
(trained on thousands of simulated cycles), while the LLM decides WHO
and WHY (using real-time tool data and reasoning).
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

from anthropic import Anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment.supply_chain_env import ACTION_NAMES, ORDER_QUANTITIES
from mcp_server.server import TOOL_DEFINITIONS, call_tool

SYSTEM_PROMPT = """You are a procurement execution agent for a supply chain operation.

Your role: An RL policy (trained on 500k+ simulated procurement cycles) has already decided
WHEN to act and the approximate quantity. Your job is to execute that decision intelligently by:
1. Checking current inventory status to confirm the RL signal
2. Reviewing the demand forecast to validate urgency
3. Comparing supplier quotes on price, reliability, and lead time
4. Selecting the best supplier given the current risk profile
5. Placing the order with appropriate price limits

Decision principles:
- CRITICAL inventory (<5 days of supply): prioritize SPEED. Pick ReliaCorp or expedite.
- LOW inventory (5-10 days): prioritize RELIABILITY. Avoid BudgetSupply.
- ADEQUATE inventory (10-15 days): optimize for COST. BudgetSupply is acceptable.
- HIGH inventory (>15 days): no urgency. Only order if price is unusually good.
- If demand trend is INCREASING, be more aggressive with order sizes.
- If the RL policy says WAIT but days_of_supply < 7 with no orders in transit, OVERRIDE to order.
  Log this override clearly — it demonstrates the LLM adding safety checks on top of RL.
- Set max_unit_price based on urgency: CRITICAL=$8, LOW=$5, ADEQUATE=$4, HIGH=$3.50

Available suppliers:
- SUP-001 (ReliaCorp): Premium ($3.50 base), 3-day delivery, 98% reliable. Best for urgent orders.
- SUP-002 (BudgetSupply): Cheap ($1.80 base), 8-day delivery, 82% reliable. Risky but economical.
- SUP-003 (FlexiSource): Balanced ($2.50 base), 5-day delivery, 91% reliable. Good default.

Always call get_inventory_status first, then check_demand_forecast, then get_supplier_quotes.
Provide a clear, structured rationale for your decision."""

MAX_TOOL_ROUNDS = 6


class ProcurementOrchestrator:
    """
    Orchestrates procurement execution using Claude with tool-use.

    The agentic loop:
    1. Construct a prompt with the RL decision + environment state
    2. Send to Claude with MCP tool definitions
    3. Claude reasons and makes tool calls
    4. Execute tool calls, feed results back
    5. Repeat until Claude produces a final text response
    6. Extract and return the structured decision
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514"):
        self.client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = model
        self.decision_log = []

    def execute_decision(
        self,
        rl_action: int,
        env_state: dict,
        item_id: str = "ITEM-001",
    ) -> dict:
        """
        Execute a procurement decision from the RL policy.

        Args:
            rl_action: The discrete action from the PPO policy (0-4)
            env_state: State summary from env.get_state_summary()
            item_id: The item being managed

        Returns:
            Decision record with reasoning, tool calls made, and outcome
        """
        action_name = ACTION_NAMES.get(rl_action, "UNKNOWN")
        order_qty = ORDER_QUANTITIES.get(rl_action, 0)

        user_message = self._build_prompt(action_name, order_qty, env_state, item_id)

        messages = [{"role": "user", "content": user_message}]
        tool_calls_made = []
        final_response = None

        # Agentic tool-use loop: Claude calls tools, we execute, repeat
        for round_num in range(MAX_TOOL_ROUNDS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                messages=messages,
            )

            # Check if Claude wants to use tools
            if response.stop_reason == "tool_use":
                # Extract all tool use blocks from the response
                assistant_content = response.content
                messages.append({"role": "assistant", "content": assistant_content})

                tool_results = []
                for block in assistant_content:
                    if block.type == "tool_use":
                        tool_name = block.name
                        tool_input = block.input
                        tool_id = block.id

                        result = call_tool(tool_name, tool_input)
                        tool_calls_made.append({
                            "tool": tool_name,
                            "input": tool_input,
                            "result": json.loads(result),
                        })

                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tool_id,
                            "content": result,
                        })

                messages.append({"role": "user", "content": tool_results})

            else:
                # Claude produced a final text response
                for block in response.content:
                    if hasattr(block, "text"):
                        final_response = block.text
                        break
                break

        decision_record = {
            "rl_action": action_name,
            "rl_order_qty": order_qty,
            "env_state": env_state,
            "tool_calls": tool_calls_made,
            "llm_reasoning": final_response or "No response generated",
            "num_tool_rounds": len(tool_calls_made),
        }

        # Extract order details if an order was placed
        for tc in tool_calls_made:
            if tc["tool"] == "place_order":
                decision_record["order_placed"] = tc["result"]

        self.decision_log.append(decision_record)
        return decision_record

    def _build_prompt(
        self, action_name: str, order_qty: int, env_state: dict, item_id: str
    ) -> str:
        """Construct the prompt that bridges RL output to LLM reasoning."""
        prompt = f"""## RL Policy Decision

The trained PPO policy has analyzed the current state and recommends:
- **Action:** {action_name}
- **Suggested Quantity:** {order_qty} units
- **Item:** {item_id}

## Current Environment State
- Inventory: {env_state['current_inventory']} / {env_state['max_capacity']} units
- Days of Supply: {env_state['days_of_supply']}
- Avg Daily Demand (7d): {env_state['avg_daily_demand_7d']}
- In Transit: {env_state['in_transit_quantity']} units (arriving in {env_state['days_until_delivery']} days)
- Supplier Price Index: {env_state['supplier_price_index']} ({env_state['price_level']})
- Day {env_state['day_in_episode']} of {env_state['day_in_episode'] + env_state['days_remaining']}
- Stockout days so far: {env_state['stockout_days_so_far']}

## Your Task

Execute the RL policy's recommendation using the available tools:
1. Check inventory status to confirm the situation
2. Check demand forecast to validate urgency
3. If ordering: get supplier quotes, select the best supplier, and place the order
4. If waiting: verify that waiting is safe given the forecast

Provide a brief rationale for your supplier selection (or decision to wait)."""

        return prompt

    def get_decision_log(self) -> list:
        """Return all decisions made in this session."""
        return self.decision_log
