"""
End-to-End Procurement Pipeline
=================================
Runs complete procurement cycles that chain all 4 components:

  Environment State → PPO Policy → LLM Orchestrator → MCP Tools → Environment

This is the demo script that shows the full system working together.

Usage:
    python -m pipeline.run_procurement_cycle                    # 5 cycles
    python -m pipeline.run_procurement_cycle --cycles 10        # 10 cycles
    python -m pipeline.run_procurement_cycle --no-llm           # RL only (no API needed)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment import SupplyChainEnv
from environment.supply_chain_env import ACTION_NAMES, ORDER_QUANTITIES
from mcp_server.simulated_data import sync_inventory_from_env
from orchestrator.agent import ProcurementOrchestrator

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def print_header(text: str, char: str = "="):
    width = 60
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def print_decision_summary(cycle: int, decision: dict):
    """Pretty-print a procurement decision."""
    print(f"\n{'─' * 60}")
    print(f"  CYCLE {cycle} DECISION SUMMARY")
    print(f"{'─' * 60}")

    state = decision["env_state"]
    print(f"  Day:              {state['day_in_episode']}")
    print(f"  Inventory:        {state['current_inventory']} / {state['max_capacity']}")
    print(f"  Days of Supply:   {state['days_of_supply']}")
    print(f"  RL Action:        {decision['rl_action']} (qty: {decision['rl_order_qty']})")
    print(f"  Tools Called:     {decision['num_tool_rounds']}")

    if "order_placed" in decision:
        order = decision["order_placed"]
        if order.get("status") == "confirmed":
            print(f"  Order Placed:     YES")
            print(f"    Supplier:       {order['supplier']}")
            print(f"    Quantity:       {order['quantity']}")
            print(f"    Unit Price:     ${order['unit_price']:.2f}")
            print(f"    Total Cost:     ${order['total_cost']:.2f}")
            print(f"    Est. Delivery:  {order['estimated_delivery_days']} days")
        else:
            print(f"  Order Status:     {order.get('status', 'unknown')}")
            if "error" in order:
                print(f"    Reason:         {order['error']}")
    else:
        print(f"  Order Placed:     NO (waiting)")

    # Truncate reasoning to keep output readable
    reasoning = decision.get("llm_reasoning", "")
    if reasoning and len(reasoning) > 200:
        reasoning = reasoning[:200] + "..."
    if reasoning:
        print(f"\n  LLM Reasoning:")
        for line in reasoning.split("\n")[:5]:
            if line.strip():
                print(f"    {line.strip()}")


def run_rl_only_cycle(model, env, n_steps: int = 5) -> list:
    """Run procurement cycles using only the RL policy (no LLM)."""
    decisions = []
    obs = env._get_obs()

    for step in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        action_name = ACTION_NAMES[action]
        qty = ORDER_QUANTITIES[action]

        state = env.get_state_summary()
        obs, reward, terminated, truncated, info = env.step(action)

        decision = {
            "cycle": step + 1,
            "rl_action": action_name,
            "rl_order_qty": qty,
            "env_state": state,
            "reward": float(reward),
            "inventory_after": int(env.inventory),
            "tool_calls": [],
            "num_tool_rounds": 0,
            "llm_reasoning": "(RL-only mode — no LLM reasoning)",
        }
        decisions.append(decision)

        print(f"\n  Day {state['day_in_episode']:3d} | "
              f"Inv: {state['current_inventory']:5d} | "
              f"Action: {action_name:14s} | "
              f"Qty: {qty:5d} | "
              f"Reward: {reward:8.1f} | "
              f"Inv After: {int(env.inventory):5d}")

        if terminated or truncated:
            break

    return decisions


def run_full_pipeline(
    model,
    env,
    orchestrator: ProcurementOrchestrator,
    n_cycles: int = 5,
    steps_between_decisions: int = 3,
) -> list:
    """
    Run the full RL + LLM pipeline.

    The RL policy is queried every `steps_between_decisions` days.
    On non-decision days, the environment just steps with WAIT.
    This simulates realistic procurement cadence (you don't re-evaluate every day).
    """
    decisions = []
    obs = env._get_obs()
    cycle = 0

    for day in range(env.episode_length):
        if day % steps_between_decisions == 0 and cycle < n_cycles:
            cycle += 1
            print_header(f"PROCUREMENT CYCLE {cycle} (Day {env.day})", "─")

            # Step 1: RL policy decides
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            state = env.get_state_summary()

            print(f"  RL Policy recommends: {ACTION_NAMES[action]} "
                  f"(qty: {ORDER_QUANTITIES[action]})")
            print(f"  Current inventory: {state['current_inventory']} units "
                  f"({state['days_of_supply']} days of supply)")

            # Step 2: Sync simulated data with environment state
            sync_inventory_from_env(env)

            # Step 3: LLM orchestrator executes the decision
            print(f"  Sending to LLM orchestrator...")
            try:
                decision = orchestrator.execute_decision(
                    rl_action=action,
                    env_state=state,
                    item_id="ITEM-001",
                )
                decision["cycle"] = cycle
                decisions.append(decision)
                print_decision_summary(cycle, decision)
            except Exception as e:
                print(f"  LLM Error: {e}")
                decision = {
                    "cycle": cycle,
                    "rl_action": ACTION_NAMES[action],
                    "rl_order_qty": ORDER_QUANTITIES[action],
                    "env_state": state,
                    "error": str(e),
                    "tool_calls": [],
                    "num_tool_rounds": 0,
                    "llm_reasoning": f"Error: {e}",
                }
                decisions.append(decision)

            # Step the environment with the RL action
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        else:
            # Non-decision day: just WAIT
            obs, reward, terminated, truncated, info = env.step(0)
            if terminated or truncated:
                break

    return decisions


def main():
    parser = argparse.ArgumentParser(description="Run procurement pipeline")
    parser.add_argument(
        "--cycles", type=int, default=5, help="Number of procurement cycles"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run RL-only mode (no LLM needed)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="claude",
        choices=["claude", "langgraph"],
        help="LLM backend: 'claude' (Anthropic API) or 'langgraph' (Ollama/local)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="ollama",
        choices=["ollama", "anthropic"],
        help="LangGraph LLM provider (default: ollama)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name for LangGraph backend (e.g., 'llama3.1', 'mistral')",
    )
    parser.add_argument(
        "--steps-between",
        type=int,
        default=3,
        help="Days between procurement decisions (default: 3)",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    # --- Load trained model ---
    model_path = MODELS_DIR / "ppo_procurement_best.zip"
    if not model_path.exists():
        print(f"No trained model found at {model_path}")
        print("Train first: python -m training.train_ppo --no-wandb")
        return

    print_header("ProcureAI — RL-Guided Procurement Pipeline")
    model = PPO.load(str(model_path))
    print(f"  Loaded PPO model from {model_path}")

    # --- Initialize environment ---
    env = SupplyChainEnv()
    obs, info = env.reset(seed=42)
    print(f"  Environment initialized (90-day episode)")
    print(f"  Starting inventory: {int(env.inventory)} units")

    if args.no_llm:
        print_header("Running RL-Only Mode")
        decisions = run_rl_only_cycle(model, env, n_steps=args.cycles)
    elif args.backend == "langgraph":
        # --- LangGraph orchestrator (Ollama / local LLMs) ---
        from dotenv import load_dotenv
        load_dotenv()
        from orchestrator.langgraph_agent import LangGraphProcurementAgent

        model_name = args.model or ("llama3.1" if args.provider == "ollama" else "claude-sonnet-4-20250514")
        orchestrator = LangGraphProcurementAgent(
            provider=args.provider, model=model_name,
        )
        print(f"  LangGraph Orchestrator ready ({args.provider}/{model_name})")

        print_header(f"Running {args.cycles} Procurement Cycles (LangGraph)")
        decisions = run_full_pipeline(
            model, env, orchestrator,
            n_cycles=args.cycles,
            steps_between_decisions=args.steps_between,
        )
    else:
        # --- Claude-native orchestrator ---
        from dotenv import load_dotenv
        load_dotenv()

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            print("\n  ERROR: ANTHROPIC_API_KEY not set.")
            print("  Set it in .env or run with --no-llm for RL-only mode.")
            print("  Or use --backend langgraph --provider ollama for local LLMs.")
            return

        orchestrator = ProcurementOrchestrator(api_key=api_key)
        print(f"  Claude Orchestrator ready (model: {orchestrator.model})")

        print_header(f"Running {args.cycles} Procurement Cycles (Claude)")
        decisions = run_full_pipeline(
            model, env, orchestrator,
            n_cycles=args.cycles,
            steps_between_decisions=args.steps_between,
        )

    # --- Print final summary ---
    print_header("PIPELINE RESULTS SUMMARY")
    final_info = env._get_info()
    print(f"  Days Simulated:    {final_info['day']}")
    print(f"  Final Inventory:   {int(final_info['inventory'])}")
    print(f"  Stockout Days:     {final_info['stockout_days']}")
    print(f"  Total Orders:      {final_info['total_orders']}")
    print(f"  Total Cost:        ${env.total_cost:.2f}")

    if final_info["day"] > 0:
        stockout_rate = final_info["stockout_days"] / final_info["day"]
        print(f"  Stockout Rate:     {stockout_rate:.1%}")

    orders_placed = [d for d in decisions if d.get("order_placed", {}).get("status") == "confirmed"]
    if orders_placed:
        print(f"\n  Orders Executed via LLM:")
        for d in orders_placed:
            o = d["order_placed"]
            print(f"    Cycle {d['cycle']}: {o['supplier']} — "
                  f"{o['quantity']} units @ ${o['unit_price']:.2f} "
                  f"(${o['total_cost']:.2f})")

    # --- Save decision log ---
    log_path = RESULTS_DIR / "pipeline_decisions.json"
    serializable = []
    for d in decisions:
        sd = {}
        for k, v in d.items():
            if isinstance(v, (np.integer, np.floating)):
                sd[k] = float(v)
            elif isinstance(v, np.ndarray):
                sd[k] = v.tolist()
            else:
                sd[k] = v
        serializable.append(sd)

    with open(log_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"\n  Decision log saved to {log_path}")


if __name__ == "__main__":
    main()
