# ProcureAI — RL-Guided Procurement Agent with MCP Tool Integration

A hybrid reinforcement learning + LLM system for supply chain procurement optimization. A PPO policy handles **when** and **how much** to order under stochastic demand, while a Claude-based LLM orchestrator uses MCP tools to decide **who** to order from and execute with reasoned justification.

## Why This Architecture?

Pure LLM agents are **reactive** — they respond when asked but can't learn optimal timing from thousands of simulated cycles. Pure RL agents are **blind** — they can optimize a reward signal but can't reason about unstructured supplier data or assess risk in context.

This system combines both:

- **RL policy** (PPO): Trained on 500k+ simulated procurement cycles, learns cost-optimal reorder timing under demand uncertainty
- **LLM orchestrator** (Claude): Receives RL decisions, uses MCP tools to compare live supplier quotes, assess reliability risk, and execute orders with full reasoning traces

Neither component could do this alone.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│              Supply Chain Environment                │
│   (inventory levels · demand signals · lead times   │
│    price feeds · supplier reliability scores)        │
└──────────────────┬──────────────────────────────────┘
                   │  state observation (6D vector)
                   ▼
┌─────────────────────────────────────────────────────┐
│              PPO Policy (RL Brain)                   │
│                                                      │
│  state → action: { WAIT | ORDER_SMALL | ORDER_MED   │
│                    | ORDER_LARGE | EXPEDITE }        │
│                                                      │
│  reward = -(holding_cost + stockout_penalty          │
│             + order_cost) × scale                    │
└──────────────────┬──────────────────────────────────┘
                   │  "ORDER_MEDIUM, qty≈500"
                   ▼
┌─────────────────────────────────────────────────────┐
│         LLM Orchestrator (Claude via API)            │
│                                                      │
│  Receives RL decision → reasons about HOW to act:   │
│  "Which supplier? What price? Any risk flags?"       │
└──────────────────┬──────────────────────────────────┘
                   │  tool calls
                   ▼
┌─────────────────────────────────────────────────────┐
│              MCP Server (4 tools)                    │
│                                                      │
│  get_inventory_status(item_id)                       │
│  get_supplier_quotes(item_id, quantity)              │
│  check_demand_forecast(item_id, horizon_days)        │
│  place_order(supplier_id, item_id, qty, price)       │
└─────────────────────────────────────────────────────┘
```

## Results

Trained PPO agent vs two baselines over 100 evaluation episodes (90-day episodes each):

| Policy | Mean Total Cost | Stockout Rate | Orders/Episode |
|--------|----------------|---------------|----------------|
| **PPO Agent** | **-20.7** | **10.7%** | 15.3 |
| Fixed Reorder Point | -24.1 | 5.5% | 8.3 |
| Naive Periodic | -22.9 | 24.2% | 12.8 |

- **14% lower total cost** vs the conservative reorder-point baseline
- **56% fewer stockouts** vs the naive periodic baseline
- PPO learned cost-optimal ordering that balances holding costs, stockout penalties, and order timing

## Project Structure

```
ProcureAI/
├── environment/
│   └── supply_chain_env.py      # Custom Gymnasium environment
├── training/
│   ├── train_ppo.py             # PPO training + evaluation pipeline
│   └── callbacks.py             # W&B logging callback
├── mcp_server/
│   ├── server.py                # MCP server with 4 procurement tools
│   └── simulated_data.py        # Supplier/inventory simulation backend
├── orchestrator/
│   └── agent.py                 # Claude LLM orchestrator with tool-use
├── pipeline/
│   └── run_procurement_cycle.py # End-to-end demo pipeline
├── models/                      # Saved PPO checkpoints
├── results/                     # Evaluation logs and decision traces
├── requirements.txt
└── .env.example
```

## Setup

### Prerequisites

- Python 3.10+ (3.13 recommended)
- Anthropic API key (for LLM orchestrator)
- W&B account (optional, for training visualization)

### Installation

```bash
git clone https://github.com/yourusername/ProcureAI.git
cd ProcureAI

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install tqdm rich  # for progress bars

# Configure API keys
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY and WANDB_API_KEY
```

## Usage

### 1. Train the RL Agent

```bash
# Full training with W&B logging (recommended)
python -m training.train_ppo

# Training without W&B
python -m training.train_ppo --no-wandb

# Quick training (fewer steps)
python -m training.train_ppo --no-wandb --timesteps 100000

# Evaluate a saved model
python -m training.train_ppo --eval-only
```

### 2. Run the Full Pipeline (RL + LLM + MCP)

```bash
# Full pipeline: PPO → Claude → MCP Tools
python -m pipeline.run_procurement_cycle --cycles 5

# RL-only mode (no API key needed)
python -m pipeline.run_procurement_cycle --no-llm --cycles 10
```

### 3. Run the MCP Server Standalone

```bash
python -m mcp_server.server
```

## Components Deep Dive

### Supply Chain Environment

A Gymnasium environment simulating single-product inventory management over 90-day episodes:

- **Demand**: Poisson distributed with sinusoidal seasonality (30-day cycle)
- **Lead times**: Normally distributed (~5 days), clipped to [2, 10]
- **Price dynamics**: Mean-reverting random walk (Ornstein-Uhlenbeck process)
- **Reward**: Negative weighted cost combining holding, stockout, and order costs
- **Action space**: 5 discrete actions (WAIT, ORDER_SMALL, ORDER_MEDIUM, ORDER_LARGE, EXPEDITE)

### PPO Training

Uses stable-baselines3's PPO implementation with:

- MlpPolicy (64×64 hidden layers with Tanh activation)
- Learning rate: 3e-4, batch size: 64, GAE lambda: 0.95
- Entropy coefficient: 0.01 for exploration
- Reward scaling (×0.001) for stable value function learning

### MCP Server

Four tools exposed via the Model Context Protocol:

| Tool | Purpose |
|------|---------|
| `get_inventory_status` | Current stock, capacity, days of supply |
| `get_supplier_quotes` | Compare 3 suppliers on price, speed, reliability |
| `check_demand_forecast` | Forecast demand with trend and confidence intervals |
| `place_order` | Execute order with validation and confirmation |

Three simulated suppliers with distinct trade-off profiles:
- **ReliaCorp** (SUP-001): Premium, fast, 98% reliable
- **BudgetSupply** (SUP-002): Cheap, slow, 82% reliable
- **FlexiSource** (SUP-003): Balanced mid-range, 91% reliable

### LLM Orchestrator

Claude-based agent that:

1. Receives the RL policy's action and environment state
2. Calls MCP tools to verify inventory, check forecasts, compare quotes
3. Selects the optimal supplier based on urgency, cost, and reliability
4. Places the order (or confirms waiting is safe)
5. Returns a structured decision log with full reasoning trace

## Key Design Decisions

**Why PPO?** Stable policy gradient method that handles discrete action spaces well. The clipped objective prevents destructive updates during training on stochastic environments.

**Why separate RL and LLM?** The RL policy learns temporal patterns (when to order) from simulation data — something LLMs can't do from a single prompt. The LLM handles the contextual reasoning (which supplier, risk assessment) that RL can't express.

**Why MCP?** The Model Context Protocol provides a standardized tool interface that works with any MCP-compatible LLM client. The tools are both callable in-process (for the demo) and as a standalone MCP server.

**Why reward scaling?** Raw procurement costs (~$1000/step) create value targets too large for the neural network. Scaling by 0.001 keeps gradients in a learnable range without changing the optimal policy.

## License

MIT
