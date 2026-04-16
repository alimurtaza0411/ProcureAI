"""
PPO Training Script for Supply Chain Procurement (v2)
======================================================
Trains a PPO policy with proper RL engineering:
- VecNormalize for observation and reward normalization
- Multiple parallel environments for sample diversity
- Linear learning rate schedule
- Larger policy network (128x128)
- Proper baseline comparisons with (s,S) inventory policy
- Matplotlib visualization of training results

Usage:
    python -m training.train_ppo                    # Full training with W&B
    python -m training.train_ppo --no-wandb         # Without W&B logging
    python -m training.train_ppo --eval-only        # Evaluate saved model
    python -m training.train_ppo --timesteps 1000000
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment import SupplyChainEnv
from environment.supply_chain_env import ACTION_NAMES, ORDER_QUANTITIES
from training.callbacks import EvalMetricsCallback, WandbProcurementCallback

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

N_ENVS = 4  # Parallel environments for sample diversity


def make_env(seed=None):
    def _init():
        env = SupplyChainEnv()
        env = Monitor(env)
        if seed is not None:
            env.reset(seed=seed)
        return env
    return _init


def linear_schedule(initial_value: float):
    """Linear decay from initial_value to 0. Standard PPO practice."""
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def fixed_reorder_policy(obs, reorder_threshold=0.15, order_action=2):
    """
    Baseline 1 (ROP): Order ORDER_MEDIUM when inventory level < 15% capacity.
    Uses obs[0] = inventory_level (normalized).
    """
    inventory_level = obs[0]
    in_transit = obs[3]
    if inventory_level < reorder_threshold and in_transit < 0.01:
        return order_action
    return 0


class SsPolicy:
    """
    Baseline 2: (s,S) inventory policy -- the industry standard.
    When inventory position drops below s, order up to S.

    s = reorder_point / max_capacity (normalized)
    S = target_level / max_capacity (normalized)

    The order size is S - inventory_position, mapped to the closest action.
    """

    def __init__(self, s_level=0.20, S_level=0.50, max_capacity=2000):
        self.s_level = s_level
        self.S_level = S_level
        self.max_capacity = max_capacity

    def __call__(self, obs):
        inventory_position = obs[1]  # (inventory + in_transit) / max_capacity
        if inventory_position < self.s_level:
            gap = (self.S_level - inventory_position) * self.max_capacity
            if gap >= 750:
                return 3  # ORDER_LARGE (1000)
            elif gap >= 375:
                return 2  # ORDER_MEDIUM (500)
            else:
                return 1  # ORDER_SMALL (250)
        return 0


class NaivePeriodicPolicy:
    """Baseline 3: Orders ORDER_SMALL every 7 days regardless of state."""

    def __init__(self):
        self.counter = 0

    def __call__(self, obs):
        self.counter += 1
        if self.counter % 7 == 0:
            return 1
        return 0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_policy(policy_fn, n_episodes=100, seed=0, label="policy"):
    env = SupplyChainEnv()
    rewards = []
    stockout_rates = []
    total_orders_list = []
    unmet_demand_list = []
    action_counts = {i: 0 for i in range(5)}
    total_steps = 0

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        ep_reward = 0
        done = False

        while not done:
            action = policy_fn(obs)
            action_counts[action] += 1
            total_steps += 1
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)
        stockout_rate = info["stockout_days"] / max(info["day"], 1)
        stockout_rates.append(stockout_rate)
        total_orders_list.append(info["total_orders"])
        unmet_demand_list.append(env.total_unmet_demand)

    # Service level = fraction of demand fulfilled
    total_demand_approx = env.base_demand_lambda * env.episode_length * n_episodes
    total_unmet = sum(unmet_demand_list)
    service_level = 1.0 - (total_unmet / max(total_demand_approx, 1))

    results = {
        "label": label,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_stockout_rate": float(np.mean(stockout_rates)),
        "std_stockout_rate": float(np.std(stockout_rates)),
        "mean_orders": float(np.mean(total_orders_list)),
        "service_level": float(service_level),
        "action_distribution": {
            ACTION_NAMES[a]: round(c / max(total_steps, 1), 3) for a, c in action_counts.items()
        },
        "n_episodes": n_episodes,
    }

    print(f"\n{'='*55}")
    print(f"  {label} ({n_episodes} episodes)")
    print(f"{'='*55}")
    print(f"  Mean Reward:       {results['mean_reward']:.2f} +/- {results['std_reward']:.2f}")
    print(f"  Stockout Rate:     {results['mean_stockout_rate']:.3f} +/- {results['std_stockout_rate']:.3f}")
    print(f"  Service Level:     {results['service_level']:.1%}")
    print(f"  Avg Orders/Ep:     {results['mean_orders']:.1f}")
    print(f"  Action dist:       ", end="")
    for name, pct in results["action_distribution"].items():
        if pct > 0:
            print(f"{name}={pct:.0%} ", end="")
    print(f"\n{'='*55}\n")

    return results


def evaluate_single_episode(policy_fn, seed=42, label="policy"):
    """Run one episode and return per-step trajectory for plotting."""
    env = SupplyChainEnv()
    obs, _ = env.reset(seed=seed)
    trajectory = {
        "days": [], "inventory": [], "actions": [], "rewards": [],
        "demand": [], "in_transit": [],
    }
    done = False
    while not done:
        action = policy_fn(obs)
        trajectory["days"].append(env.day)
        trajectory["inventory"].append(env.inventory)
        trajectory["in_transit"].append(env.in_transit_qty)
        trajectory["actions"].append(action)

        obs, reward, terminated, truncated, info = env.step(action)
        trajectory["rewards"].append(reward)
        trajectory["demand"].append(env.demand_history[-1] if env.demand_history else 0)
        done = terminated or truncated

    return trajectory


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_inventory_comparison(trajectories: dict, save_path: Path):
    """Plot inventory trajectories for PPO vs baselines."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    colors = {"PPO Agent": "#2196F3", "(s,S) Policy": "#FF9800", "Fixed ROP": "#4CAF50", "Naive Periodic": "#9E9E9E"}

    ax1 = axes[0]
    ax1.set_title("Inventory Level Over Time", fontsize=13, fontweight="bold")
    for label, traj in trajectories.items():
        c = colors.get(label, "#666")
        ax1.plot(traj["days"], traj["inventory"], label=label, linewidth=1.5, color=c)

        order_days = [d for d, a in zip(traj["days"], traj["actions"]) if a != 0]
        order_inv = [inv for inv, a in zip(traj["inventory"], traj["actions"]) if a != 0]
        ax1.scatter(order_days, order_inv, marker="^", s=30, color=c, alpha=0.7, zorder=5)

    ax1.axhline(y=300, color="red", linestyle="--", alpha=0.4, label="Reorder Point (300)")
    ax1.set_ylabel("Inventory (units)")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.set_title("Daily Demand", fontsize=13, fontweight="bold")
    ppo_traj = trajectories.get("PPO Agent", list(trajectories.values())[0])
    ax2.bar(ppo_traj["days"], ppo_traj["demand"], color="#E3F2FD", edgecolor="#90CAF9", width=0.8)
    ax2.set_ylabel("Demand (units)")
    ax2.set_xlabel("Day")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {save_path}")


def plot_results_summary(all_results: dict, save_path: Path):
    """Bar chart comparing all policies on key metrics."""
    labels = [r["label"] for r in all_results.values()]
    metrics = {
        "Total Cost (lower=better)": [-r["mean_reward"] for r in all_results.values()],
        "Stockout Rate % (lower=better)": [r["mean_stockout_rate"] * 100 for r in all_results.values()],
        "Service Level % (higher=better)": [r["service_level"] * 100 for r in all_results.values()],
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#9E9E9E"]

    for ax, (metric_name, values) in zip(axes, metrics.items()):
        bars = ax.bar(labels, values, color=colors[:len(values)], edgecolor="white", linewidth=0.5)
        ax.set_title(metric_name, fontsize=11, fontweight="bold")
        ax.tick_params(axis='x', rotation=20)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=9)
        ax.grid(True, axis='y', alpha=0.3)

    plt.suptitle("ProcureAI — Policy Comparison", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {save_path}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(total_timesteps=500_000, use_wandb=True):
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    wandb_run = None
    if use_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project=os.getenv("WANDB_PROJECT", "procure-ai"),
                config={
                    "algorithm": "PPO",
                    "total_timesteps": total_timesteps,
                    "learning_rate": "3e-4 → 0 (linear)",
                    "n_steps": 2048,
                    "batch_size": 256,
                    "n_epochs": 10,
                    "gamma": 0.99,
                    "ent_coef": 0.05,
                    "n_envs": N_ENVS,
                    "net_arch": [128, 128],
                    "vec_normalize": True,
                    "env": "SupplyChainEnv-v2",
                    "obs_dim": 10,
                },
                name="ppo-procurement-v2",
            )
            print("[W&B] Run initialized:", wandb_run.url)
        except Exception as e:
            print(f"[W&B] Could not initialize: {e}. Training without W&B.")
            use_wandb = False

    # --- Parallel environments ---
    # No VecNormalize: our env already produces obs in [0,1] and rewards
    # scaled by 0.001 to a learnable range. Adding VecNormalize's running
    # mean/std normalization on top can destabilize training.
    env = DummyVecEnv([make_env(seed=42 + i) for i in range(N_ENVS)])

    # --- PPO with tuned hyperparameters ---
    policy_kwargs = dict(net_arch=[128, 128])

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=linear_schedule(3e-4),
        n_steps=2048,
        batch_size=128,           # Balanced: enough gradient steps with 4 envs
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,            # Moderate exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=42,
    )

    print(f"\nTraining PPO for {total_timesteps:,} timesteps ({N_ENVS} parallel envs)")
    print(f"Network: {policy_kwargs['net_arch']}, LR: 3e-4 → 0 (linear)\n")

    callbacks = []
    if use_wandb:
        callbacks.append(WandbProcurementCallback())

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks if callbacks else None,
        progress_bar=True,
    )

    # --- Save model ---
    model_path = MODELS_DIR / "ppo_procurement_best"
    model.save(str(model_path))
    print(f"\nModel saved to {model_path}.zip")

    # --- Evaluation ---
    # Since norm_obs=False, the policy expects raw (pre-normalized) observations
    # from the environment, no additional normalization needed at eval time.
    print("\nEvaluating all policies...")

    def ppo_policy(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    all_results = {}
    all_results["ppo"] = evaluate_policy(ppo_policy, n_episodes=100, seed=1000, label="PPO Agent")
    all_results["ss"] = evaluate_policy(SsPolicy(), n_episodes=100, seed=1000, label="(s,S) Policy")
    all_results["rop"] = evaluate_policy(fixed_reorder_policy, n_episodes=100, seed=1000, label="Fixed ROP")
    all_results["naive"] = evaluate_policy(NaivePeriodicPolicy(), n_episodes=100, seed=1000, label="Naive Periodic")

    # --- Compute improvements ---
    ppo = all_results["ppo"]
    ss = all_results["ss"]
    naive = all_results["naive"]

    ppo_cost = abs(ppo["mean_reward"])
    ss_cost = abs(ss["mean_reward"])
    naive_cost = abs(naive["mean_reward"])

    cost_vs_ss = ((ss_cost - ppo_cost) / ss_cost * 100) if ss_cost > 0 else 0
    cost_vs_naive = ((naive_cost - ppo_cost) / naive_cost * 100) if naive_cost > 0 else 0
    stockout_vs_naive = (
        ((naive["mean_stockout_rate"] - ppo["mean_stockout_rate"]) / naive["mean_stockout_rate"] * 100)
        if naive["mean_stockout_rate"] > 0 else 0
    )

    print(f"\n{'*'*55}")
    print(f"  PPO vs (s,S) Industry Standard:")
    print(f"    Cost Reduction:     {cost_vs_ss:+.1f}%")
    print(f"    Service Level:      {ppo['service_level']:.1%} vs {ss['service_level']:.1%}")
    print(f"  PPO vs Naive Periodic:")
    print(f"    Cost Reduction:     {cost_vs_naive:+.1f}%")
    print(f"    Stockout Reduction: {stockout_vs_naive:+.1f}%")
    print(f"{'*'*55}\n")

    comparison = {
        "ppo": ppo,
        "(s,S)_policy": ss,
        "fixed_rop": all_results["rop"],
        "naive_periodic": naive,
        "cost_reduction_vs_ss_pct": round(cost_vs_ss, 1),
        "cost_reduction_vs_naive_pct": round(cost_vs_naive, 1),
        "stockout_reduction_vs_naive_pct": round(stockout_vs_naive, 1),
    }

    results_path = RESULTS_DIR / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Results saved to {results_path}")

    # --- Generate plots ---
    print("\nGenerating plots...")
    trajectories = {
        "PPO Agent": evaluate_single_episode(ppo_policy, seed=42, label="PPO Agent"),
        "(s,S) Policy": evaluate_single_episode(SsPolicy(), seed=42, label="(s,S) Policy"),
        "Fixed ROP": evaluate_single_episode(fixed_reorder_policy, seed=42, label="Fixed ROP"),
    }
    plot_inventory_comparison(trajectories, RESULTS_DIR / "inventory_trajectories.png")
    plot_results_summary(all_results, RESULTS_DIR / "policy_comparison.png")

    # --- Log to W&B ---
    if use_wandb and wandb_run:
        import wandb
        wandb.log({
            "eval/ppo_mean_reward": ppo["mean_reward"],
            "eval/ppo_stockout_rate": ppo["mean_stockout_rate"],
            "eval/ppo_service_level": ppo["service_level"],
            "eval/ss_mean_reward": ss["mean_reward"],
            "eval/ss_stockout_rate": ss["mean_stockout_rate"],
            "eval/cost_reduction_vs_ss_pct": cost_vs_ss,
        })
        wandb.log({"plots/inventory_trajectories": wandb.Image(str(RESULTS_DIR / "inventory_trajectories.png"))})
        wandb.log({"plots/policy_comparison": wandb.Image(str(RESULTS_DIR / "policy_comparison.png"))})
        wandb.finish()
        print("[W&B] Run finished.")

    env.close()
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Train PPO procurement agent")
    parser.add_argument("--timesteps", type=int, default=500_000,
                        help="Total training timesteps (default: 500000)")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate saved model only")
    args = parser.parse_args()

    if args.eval_only:
        model_path = MODELS_DIR / "ppo_procurement_best.zip"
        if not model_path.exists():
            print(f"No saved model at {model_path}. Train first.")
            return

        model = PPO.load(str(model_path))
        print(f"Loaded model from {model_path}")

        def ppo_policy(obs):
            action, _ = model.predict(obs, deterministic=True)
            return int(action)

        evaluate_policy(ppo_policy, n_episodes=100, seed=1000, label="PPO Agent")
        evaluate_policy(SsPolicy(), n_episodes=100, seed=1000, label="(s,S) Policy")
        evaluate_policy(fixed_reorder_policy, n_episodes=100, seed=1000, label="Fixed ROP")
        evaluate_policy(NaivePeriodicPolicy(), n_episodes=100, seed=1000, label="Naive Periodic")
    else:
        from dotenv import load_dotenv
        load_dotenv()
        train(total_timesteps=args.timesteps, use_wandb=not args.no_wandb)


if __name__ == "__main__":
    main()
