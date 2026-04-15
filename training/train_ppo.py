"""
PPO Training Script for Supply Chain Procurement
==================================================
Trains a PPO policy on the custom SupplyChainEnv using stable-baselines3.
Compares trained agent against a fixed reorder-point baseline.

Usage:
    python -m training.train_ppo                    # Full training with W&B
    python -m training.train_ppo --no-wandb         # Without W&B logging
    python -m training.train_ppo --eval-only        # Evaluate saved model
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment import SupplyChainEnv
from training.callbacks import EvalMetricsCallback, WandbProcurementCallback

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def make_env(seed=None):
    """Factory function for creating monitored environments."""

    def _init():
        env = SupplyChainEnv()
        env = Monitor(env)
        if seed is not None:
            env.reset(seed=seed)
        return env

    return _init


def fixed_reorder_policy(obs, reorder_threshold=0.15, order_action=2):
    """
    Baseline 1 (conservative): fixed reorder-point policy.
    Orders ORDER_MEDIUM whenever inventory drops below 15% of capacity.
    Common industry heuristic (the "ROP" or reorder point method).
    """
    inventory_level = obs[0]
    in_transit = obs[2]

    if inventory_level < reorder_threshold and in_transit < 0.01:
        return order_action
    return 0


class NaivePeriodicPolicy:
    """
    Baseline 2 (naive): orders ORDER_SMALL every 7 days regardless of state.
    Represents a simplistic fixed-schedule approach with no state awareness.
    """

    def __init__(self):
        self.counter = 0

    def __call__(self, obs):
        self.counter += 1
        if self.counter % 7 == 0:
            return 1  # ORDER_SMALL
        return 0


def evaluate_policy(policy_fn, n_episodes=100, seed=0, label="policy"):
    """
    Evaluate a policy function over n_episodes.
    Returns a dict of performance metrics.
    """
    env = SupplyChainEnv()
    rewards = []
    stockout_rates = []
    total_orders_list = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        ep_reward = 0
        done = False

        while not done:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)
        stockout_rate = info["stockout_days"] / max(info["day"], 1)
        stockout_rates.append(stockout_rate)
        total_orders_list.append(info["total_orders"])

    results = {
        "label": label,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_stockout_rate": float(np.mean(stockout_rates)),
        "std_stockout_rate": float(np.std(stockout_rates)),
        "mean_orders": float(np.mean(total_orders_list)),
        "n_episodes": n_episodes,
    }

    print(f"\n{'='*50}")
    print(f"  {label} Evaluation ({n_episodes} episodes)")
    print(f"{'='*50}")
    print(f"  Mean Reward:       {results['mean_reward']:.1f} +/- {results['std_reward']:.1f}")
    print(f"  Stockout Rate:     {results['mean_stockout_rate']:.3f} +/- {results['std_stockout_rate']:.3f}")
    print(f"  Avg Orders/Ep:     {results['mean_orders']:.1f}")
    print(f"{'='*50}\n")

    return results


def train(total_timesteps=100_000, use_wandb=True):
    """
    Train PPO on the supply chain environment.

    PPO (Proximal Policy Optimization) is chosen because:
    1. It's stable -- the clipped objective prevents destructive policy updates
    2. It works well with discrete action spaces
    3. It handles stochastic environments gracefully
    4. stable-baselines3 provides a battle-tested implementation
    """
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # --- Initialize W&B ---
    wandb_run = None
    if use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=os.getenv("WANDB_PROJECT", "procure-ai"),
                config={
                    "algorithm": "PPO",
                    "total_timesteps": total_timesteps,
                    "learning_rate": 3e-4,
                    "n_steps": 2048,
                    "batch_size": 64,
                    "n_epochs": 10,
                    "gamma": 0.99,
                    "env": "SupplyChainEnv",
                    "episode_length": 90,
                    "base_demand": 50.0,
                },
                name="ppo-procurement",
            )
            print("[W&B] Run initialized:", wandb_run.url)
        except Exception as e:
            print(f"[W&B] Could not initialize: {e}. Training without W&B.")
            use_wandb = False

    # --- Create vectorized environment ---
    env = DummyVecEnv([make_env(seed=42)])

    # --- Initialize PPO ---
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,       # Entropy bonus encourages exploration
        verbose=1,
        seed=42,
    )

    print(f"\nTraining PPO for {total_timesteps:,} timesteps...")
    print(f"Policy network: {model.policy}")
    print()

    # --- Train ---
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

    # --- Evaluate trained agent vs baseline ---
    print("\nEvaluating trained PPO agent...")

    def ppo_policy(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    ppo_results = evaluate_policy(ppo_policy, n_episodes=100, seed=1000, label="PPO Agent")

    print("Evaluating fixed reorder-point baseline (conservative)...")
    baseline_results = evaluate_policy(
        fixed_reorder_policy, n_episodes=100, seed=1000, label="Fixed Reorder Baseline"
    )

    print("Evaluating naive periodic baseline...")
    naive_results = evaluate_policy(
        NaivePeriodicPolicy(), n_episodes=100, seed=1000, label="Naive Periodic Baseline"
    )

    # --- Compute improvements ---
    rop_cost = abs(baseline_results["mean_reward"])
    ppo_cost = abs(ppo_results["mean_reward"])
    naive_cost = abs(naive_results["mean_reward"])

    cost_vs_rop = ((rop_cost - ppo_cost) / rop_cost * 100) if rop_cost > 0 else 0
    cost_vs_naive = ((naive_cost - ppo_cost) / naive_cost * 100) if naive_cost > 0 else 0

    naive_stockout = naive_results["mean_stockout_rate"]
    ppo_stockout = ppo_results["mean_stockout_rate"]
    stockout_vs_naive = (
        ((naive_stockout - ppo_stockout) / naive_stockout * 100)
        if naive_stockout > 0 else 0
    )

    comparison = {
        "ppo": ppo_results,
        "baseline_rop": baseline_results,
        "baseline_naive": naive_results,
        "cost_reduction_vs_rop_pct": round(cost_vs_rop, 1),
        "cost_reduction_vs_naive_pct": round(cost_vs_naive, 1),
        "stockout_reduction_vs_naive_pct": round(stockout_vs_naive, 1),
    }

    print(f"\n{'*'*50}")
    print(f"  PPO vs Fixed Reorder Point:")
    print(f"    Cost Reduction:     {cost_vs_rop:.1f}%")
    print(f"  PPO vs Naive Periodic:")
    print(f"    Cost Reduction:     {cost_vs_naive:.1f}%")
    print(f"    Stockout Reduction: {stockout_vs_naive:.1f}%")
    print(f"{'*'*50}\n")

    # --- Save results ---
    results_path = RESULTS_DIR / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Results saved to {results_path}")

    # --- Log final metrics to W&B ---
    if use_wandb and wandb_run:
        import wandb

        wandb.log(
            {
                "eval/ppo_mean_reward": ppo_results["mean_reward"],
                "eval/ppo_stockout_rate": ppo_results["mean_stockout_rate"],
                "eval/rop_stockout_rate": baseline_results["mean_stockout_rate"],
                "eval/naive_stockout_rate": naive_results["mean_stockout_rate"],
                "eval/cost_reduction_vs_rop_pct": cost_vs_rop,
                "eval/cost_reduction_vs_naive_pct": cost_vs_naive,
            }
        )
        wandb.finish()
        print("[W&B] Run finished.")

    env.close()
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Train PPO procurement agent")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
        help="Total training timesteps (default: 100000)",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Only evaluate a saved model (skip training)",
    )
    args = parser.parse_args()

    if args.eval_only:
        model_path = MODELS_DIR / "ppo_procurement_best.zip"
        if not model_path.exists():
            print(f"No saved model found at {model_path}. Train first.")
            return

        model = PPO.load(str(model_path))
        print(f"Loaded model from {model_path}")

        def ppo_policy(obs):
            action, _ = model.predict(obs, deterministic=True)
            return int(action)

        evaluate_policy(ppo_policy, n_episodes=100, seed=1000, label="PPO Agent")
        evaluate_policy(
            fixed_reorder_policy, n_episodes=100, seed=1000, label="Fixed Reorder Baseline"
        )
        evaluate_policy(
            NaivePeriodicPolicy(), n_episodes=100, seed=1000, label="Naive Periodic Baseline"
        )
    else:
        from dotenv import load_dotenv

        load_dotenv()
        train(total_timesteps=args.timesteps, use_wandb=not args.no_wandb)


if __name__ == "__main__":
    main()
