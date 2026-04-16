# ProcureAI — RL-Guided Procurement Agent with MCP Tool Integration

A hybrid reinforcement learning + LLM system for supply chain procurement optimization. A PPO policy handles **when** and **how much** to order under stochastic demand, while a Claude-based LLM orchestrator uses MCP tools to decide **who** to order from and execute with reasoned justification.

## Why This Architecture?

Pure LLM agents are **reactive** — they respond when asked but can't learn optimal timing from thousands of simulated cycles. Pure RL agents are **blind** — they can optimize a reward signal but can't reason about unstructured supplier data or assess risk in context.

This system combines both:

- **RL policy** (PPO): Trained on 2M+ simulated procurement steps, learns cost-optimal reorder timing under demand uncertainty
- **LLM orchestrator** (Claude): Receives RL decisions, uses MCP tools to compare live supplier quotes, assess reliability risk, and execute orders with full reasoning traces

Neither component could do this alone.

## Results

PPO agent trained for 2M timesteps vs three baselines (100 evaluation episodes, 90-day episodes):

| Policy | Total Cost | Stockout Rate | Service Level | Orders/Episode |
|--------|-----------|---------------|---------------|----------------|
| **PPO Agent** | **19.3** | **5.3%** | **96.8%** | 16.7 |
| (s,S) Industry Standard | 27.1 | 1.7% | 98.7% | 8.9 |
| Fixed Reorder Point | 25.1 | 5.5% | 95.2% | 8.3 |
| Naive Periodic | 31.6 | 24.2% | 78.3% | 12.8 |

**Key findings:**
- **29% lower total cost** vs the industry-standard (s,S) inventory policy
- **78% fewer stockouts** vs the naive periodic baseline
- **97% service level** while maintaining the lowest total cost
- PPO learned a high-frequency small-order strategy that minimizes holding costs while maintaining flow — a behavior no hand-coded heuristic was designed to produce

![Policy Comparison](results/policy_comparison.png)
![Inventory Trajectories](results/inventory_trajectories.png)

## Architecture

```
┌─────────────────────────────────────────────────────┐
│              Supply Chain Environment                │
│   (inventory · demand signals · lead times          │
│    price feeds · seasonal patterns)                  │
└──────────────────┬──────────────────────────────────┘
                   │  10D state observation
                   ▼
┌─────────────────────────────────────────────────────┐
│              PPO Policy (RL Brain)                   │
│                                                      │
│  [128×128 MLP] → action: { WAIT | ORDER_SMALL       │
│     | ORDER_MEDIUM | ORDER_LARGE | EXPEDITE }        │
│                                                      │
│  reward = -(holding_cost + stockout_penalty          │
│             + order_cost) × 0.001                    │
└──────────────────┬──────────────────────────────────┘
                   │  action + state summary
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

## Project Structure

```
ProcureAI/
├── environment/
│   └── supply_chain_env.py      # Custom Gymnasium env (10D obs, 5 actions)
├── training/
│   ├── train_ppo.py             # PPO training + eval + plotting pipeline
│   └── callbacks.py             # W&B logging callback
├── mcp_server/
│   ├── server.py                # MCP server with 4 procurement tools
│   └── simulated_data.py        # Supplier/inventory simulation backend
├── orchestrator/
│   ├── agent.py                 # Claude-native orchestrator (Anthropic SDK)
│   └── langgraph_agent.py       # LangGraph orchestrator (Ollama / local LLMs)
├── pipeline/
│   └── run_procurement_cycle.py # End-to-end demo pipeline
├── models/                      # Saved PPO checkpoints
├── results/                     # Evaluation logs, plots, decision traces
├── requirements.txt
└── .env.example
```

## Setup

### Prerequisites

- Python 3.10+ (3.13 recommended)
- **Option A**: Anthropic API key (for Claude orchestrator)
- **Option B**: [Ollama](https://ollama.ai) installed (for local LLM orchestrator — free, no API key)
- W&B account (optional, for training visualization)

### Installation

```bash
git clone https://github.com/yourusername/ProcureAI.git
cd ProcureAI

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install tqdm rich

cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY (only needed for Claude backend)
```

### Setting Up Ollama (for Local LLM)

```bash
# Install Ollama (macOS)
brew install ollama

# Pull a model with tool-calling support
ollama pull llama3.1          # 8B, good tool-calling
ollama pull qwen2.5           # 7B, strong tool-use
ollama pull mistral           # 7B, fast

# Ollama runs automatically — no API key needed
```

## Usage

### 1. Train the RL Agent

```bash
# Full training with W&B logging
python -m training.train_ppo

# Without W&B (faster start)
python -m training.train_ppo --no-wandb

# Custom timesteps (default: 500k, best results at 2M)
python -m training.train_ppo --no-wandb --timesteps 2000000

# Evaluate a saved model against all baselines
python -m training.train_ppo --eval-only
```

Training produces:
- `models/ppo_procurement_best.zip` — trained PPO model
- `results/training_results.json` — evaluation metrics
- `results/inventory_trajectories.png` — per-day inventory plot
- `results/policy_comparison.png` — bar chart comparing all policies

### 2. Run the Full Pipeline (RL + LLM + MCP)

```bash
# --- Claude backend (requires ANTHROPIC_API_KEY in .env) ---
python -m pipeline.run_procurement_cycle --backend claude --cycles 5

# --- LangGraph + Ollama (local, free, no API key) ---
python -m pipeline.run_procurement_cycle --backend langgraph --provider ollama --model llama3.1

# --- LangGraph + Claude (uses LangChain's Anthropic adapter) ---
python -m pipeline.run_procurement_cycle --backend langgraph --provider anthropic

# --- RL-only mode (no LLM needed at all) ---
python -m pipeline.run_procurement_cycle --no-llm --cycles 10
```

### 3. Run the MCP Server Standalone

```bash
python -m mcp_server.server
```

## Components Deep Dive

### Supply Chain Environment (v2)

A Gymnasium environment simulating single-product inventory management over 90-day episodes:

- **Observation space (10D)**: inventory level, inventory position (stock + in-transit), days of supply, in-transit quantity, demand trend, price index, delivery countdown, seasonal phase (sin/cos), pending order ratio
- **Action space**: 5 discrete actions (WAIT, ORDER_SMALL=250, ORDER_MEDIUM=500, ORDER_LARGE=1000, EXPEDITE=500)
- **Demand**: Poisson distributed with sinusoidal seasonality (30-day cycle)
- **Lead times**: Normally distributed (~5 days), clipped to [2, 10]
- **Price dynamics**: Mean-reverting Ornstein-Uhlenbeck process
- **Concurrent orders**: Up to 3 orders in transit simultaneously

### PPO Training Pipeline

- **Architecture**: 128x128 MLP with Tanh activations
- **Learning rate**: Linear schedule (3e-4 → 0)
- **4 parallel environments** for sample diversity
- **Reward scaling**: Raw costs × 0.001 to keep value targets in a learnable range
- **Baselines**: (s,S) policy (industry standard), fixed reorder point, naive periodic
- **Automated plotting**: Inventory trajectories and policy comparison charts

### MCP Server (4 Tools)

| Tool | Purpose |
|------|---------|
| `get_inventory_status` | Current stock, capacity, days of supply |
| `get_supplier_quotes` | Compare 3 suppliers on price, speed, reliability |
| `check_demand_forecast` | Forecast demand with trend and confidence intervals |
| `place_order` | Execute order with validation and confirmation |

Three simulated suppliers with distinct profiles:
- **ReliaCorp** (SUP-001): Premium ($3.50), 3-day delivery, 98% reliable
- **BudgetSupply** (SUP-002): Budget ($1.80), 8-day delivery, 82% reliable
- **FlexiSource** (SUP-003): Balanced ($2.50), 5-day delivery, 91% reliable

### LLM Orchestrator (Dual Backend)

Two orchestrator implementations with the same interface:

**Claude-native** (`orchestrator/agent.py`): Uses Anthropic SDK directly. Lower latency, native tool-use protocol.

**LangGraph** (`orchestrator/langgraph_agent.py`): Uses LangChain + LangGraph for a stateful agent graph. Supports swappable LLM backends:

```
┌──────────┐     tool calls     ┌───────────┐
│  Agent   │ ──────────────────>│   Tools   │
│  (LLM)   │ <──────────────────│  (4 MCP)  │
└────┬─────┘    tool results    └───────────┘
     │ final answer
     ▼
┌──────────┐
│  Output  │
└──────────┘
```

| Provider | Models | Cost | Speed |
|----------|--------|------|-------|
| Ollama (local) | llama3.1, mistral, qwen2.5 | Free | Fast (no network) |
| Anthropic (cloud) | Claude Sonnet/Opus | API cost | Fast |

Both backends share urgency-aware decision logic:
- CRITICAL inventory (<5 days supply): Prioritize speed, pick ReliaCorp
- LOW inventory (5-10 days): Prioritize reliability, avoid BudgetSupply
- ADEQUATE inventory (10-15 days): Optimize for cost
- HIGH inventory (>15 days): Only order if price is unusually good
- Can override RL WAIT decisions when stockout risk is detected

## Key Design Decisions

**Why PPO?** Stable policy gradient method with clipped objective. Handles discrete action spaces and stochastic environments well. The linear LR schedule enables convergence without overshooting.

**Why separate RL and LLM?** The RL policy learns temporal patterns (when to order) from 2M+ simulated steps — impossible for an LLM from a single prompt. The LLM handles contextual reasoning (which supplier, risk assessment) that RL can't express as a numerical signal.

**Why 10D observations?** The v1 (6D) observation lacked critical signals. Adding inventory position, days-of-supply, and seasonal phase features gave the policy the information it needs to time orders optimally.

**Why LangGraph?** The LangGraph orchestrator decouples the agent logic from the LLM provider. This means you can run the full pipeline with a local Ollama model (free, private, offline) or swap in any LangChain-compatible model without changing the tool-calling graph. The agent→tools→agent loop is the same architecture as the Claude-native version, just expressed as a compiled state graph.

**Why MCP?** The Model Context Protocol provides a standardized tool interface. Tools work both in-process (for the demo) and as a standalone MCP server for integration with any MCP-compatible client.

## License

MIT
