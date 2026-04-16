"""
LangGraph Procurement Orchestrator
====================================
An alternative to the Claude-native orchestrator that uses LangGraph for
agentic tool-calling. Supports multiple LLM backends:

- Local models via Ollama (llama3, mistral, qwen2.5, etc.)
- Claude via LangChain's Anthropic integration
- Any LangChain-compatible ChatModel

The graph architecture:

    ┌──────────┐     tool calls     ┌───────────┐
    │  Agent   │ ──────────────────>│   Tools   │
    │  (LLM)   │ <──────────────────│  (4 MCP)  │
    └────┬─────┘    tool results    └───────────┘
         │
         │ final answer
         ▼
    ┌──────────┐
    │  Output  │
    └──────────┘

Usage:
    # With Ollama (local, free)
    agent = LangGraphProcurementAgent(provider="ollama", model="llama3.1")

    # With Claude (API)
    agent = LangGraphProcurementAgent(provider="anthropic", model="claude-sonnet-4-20250514")
"""

import json
import os
import sys
from pathlib import Path
from typing import Annotated, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment.supply_chain_env import ACTION_NAMES, ORDER_QUANTITIES
from mcp_server.server import call_tool as mcp_call_tool

SYSTEM_PROMPT = """You are a procurement execution agent for a supply chain operation.

An RL policy (trained on 2M+ simulated procurement cycles) has decided WHEN to act
and the approximate quantity. Your job is to execute that decision using tools:

1. Call get_inventory_status to confirm inventory levels
2. Call check_demand_forecast to validate urgency
3. Call get_supplier_quotes to compare options
4. Call place_order to execute (if ordering)

Decision principles:
- CRITICAL inventory (<5 days supply): prioritize SPEED → pick ReliaCorp (SUP-001)
- LOW inventory (5-10 days): prioritize RELIABILITY → avoid BudgetSupply
- ADEQUATE inventory (10-15 days): optimize for COST → BudgetSupply acceptable
- HIGH inventory (>15 days): only order if price is unusually good
- If RL says WAIT but days_of_supply < 7, OVERRIDE and order anyway
- Set max_unit_price: CRITICAL=$8, LOW=$5, ADEQUATE=$4, HIGH=$3.50

Suppliers:
- SUP-001 ReliaCorp: $3.50 base, 3-day, 98% reliable
- SUP-002 BudgetSupply: $1.80 base, 8-day, 82% reliable
- SUP-003 FlexiSource: $2.50 base, 5-day, 91% reliable

After gathering data and placing the order (or deciding to wait), provide a brief
structured rationale for your decision."""


# ---------------------------------------------------------------------------
# LangChain tool wrappers around MCP tools
# ---------------------------------------------------------------------------

@tool
def get_inventory_status(item_id: str) -> str:
    """Get current inventory status: stock level, capacity, days of supply, reorder urgency."""
    return mcp_call_tool("get_inventory_status", {"item_id": item_id})


@tool
def get_supplier_quotes(item_id: str, quantity: int) -> str:
    """Get price quotes from all 3 suppliers for a given item and quantity. Compare on price, lead time, reliability."""
    return mcp_call_tool("get_supplier_quotes", {"item_id": item_id, "quantity": quantity})


@tool
def check_demand_forecast(item_id: str, horizon_days: int = 14) -> str:
    """Get demand forecast: expected daily demand, trend direction, confidence intervals."""
    return mcp_call_tool("check_demand_forecast", {"item_id": item_id, "horizon_days": horizon_days})


@tool
def place_order(supplier_id: str, item_id: str, quantity: int, max_unit_price: float) -> str:
    """Place a procurement order with a supplier. Validates against minimums and price limits."""
    return mcp_call_tool("place_order", {
        "supplier_id": supplier_id, "item_id": item_id,
        "quantity": quantity, "max_unit_price": max_unit_price,
    })


TOOLS = [get_inventory_status, get_supplier_quotes, check_demand_forecast, place_order]


# ---------------------------------------------------------------------------
# LangGraph state and graph definition
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def create_llm(provider: str, model: str, temperature: float = 0.1):
    """Factory for LLM backends. Keeps provider logic in one place."""
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=temperature)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            api_key=os.getenv("ANTHROPIC_API_KEY"),
        )
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'ollama' or 'anthropic'.")


def build_graph(llm_with_tools):
    """
    Build the LangGraph agent graph:

        START → agent → should_continue? → tools → agent → ... → END

    The 'agent' node calls the LLM. If the LLM returns tool calls,
    we route to the 'tools' node which executes them. Results flow
    back to 'agent' for the next reasoning step. When the LLM produces
    a final text response (no tool calls), we route to END.
    """

    def agent_node(state: AgentState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return "end"

    tool_node = ToolNode(TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")

    return graph.compile()


# ---------------------------------------------------------------------------
# Orchestrator class (same interface as ProcurementOrchestrator)
# ---------------------------------------------------------------------------

class LangGraphProcurementAgent:
    """
    LangGraph-based procurement orchestrator. Drop-in replacement for
    ProcurementOrchestrator with the same execute_decision() interface.

    Supports local LLMs (Ollama) and cloud LLMs (Anthropic) via LangChain.
    """

    def __init__(
        self,
        provider: str = "ollama",
        model: str = "llama3.1",
        temperature: float = 0.1,
    ):
        self.provider = provider
        self.model = model
        self.llm = create_llm(provider, model, temperature)
        self.llm_with_tools = self.llm.bind_tools(TOOLS)
        self.graph = build_graph(self.llm_with_tools)
        self.decision_log = []

    def execute_decision(
        self,
        rl_action: int,
        env_state: dict,
        item_id: str = "ITEM-001",
    ) -> dict:
        """
        Execute a procurement decision — same interface as ProcurementOrchestrator.
        """
        action_name = ACTION_NAMES.get(rl_action, "UNKNOWN")
        order_qty = ORDER_QUANTITIES.get(rl_action, 0)

        user_message = self._build_prompt(action_name, order_qty, env_state, item_id)

        initial_state = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_message),
            ]
        }

        # Run the graph -- it loops agent→tools→agent until done
        result = self.graph.invoke(initial_state, {"recursion_limit": 15})

        # Extract results from the message history
        tool_calls_made = []
        final_response = None

        for msg in result["messages"]:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls_made.append({
                        "tool": tc["name"],
                        "input": tc["args"],
                    })
            elif isinstance(msg, ToolMessage):
                # Attach result to the matching tool call
                try:
                    result_data = json.loads(msg.content)
                except (json.JSONDecodeError, TypeError):
                    result_data = msg.content
                if tool_calls_made:
                    tool_calls_made[-1]["result"] = result_data
            elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                final_response = msg.content

        decision_record = {
            "rl_action": action_name,
            "rl_order_qty": order_qty,
            "env_state": env_state,
            "tool_calls": tool_calls_made,
            "llm_reasoning": final_response or "No response generated",
            "num_tool_rounds": len(tool_calls_made),
            "backend": f"{self.provider}/{self.model}",
        }

        for tc in tool_calls_made:
            if tc["tool"] == "place_order" and isinstance(tc.get("result"), dict):
                decision_record["order_placed"] = tc["result"]

        self.decision_log.append(decision_record)
        return decision_record

    def _build_prompt(
        self, action_name: str, order_qty: int, env_state: dict, item_id: str
    ) -> str:
        return f"""## RL Policy Decision

The trained PPO policy recommends:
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

    def get_decision_log(self) -> list:
        return self.decision_log
