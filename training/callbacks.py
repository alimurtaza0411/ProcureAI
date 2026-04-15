"""
W&B Callback for PPO Training
==============================
Custom callback that logs procurement-specific metrics to Weights & Biases
on each episode completion. This goes beyond SB3's default logging to track
domain-relevant KPIs: stockout rate, inventory efficiency, order frequency.
"""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class WandbProcurementCallback(BaseCallback):
    """
    Logs episode-level supply chain metrics to W&B.

    SB3's built-in logger only tracks generic RL metrics (ep_reward, ep_len).
    This callback extracts domain-specific info from the environment's info dict
    to give visibility into procurement performance during training.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_stockout_rates = []
        self.episode_order_counts = []

    def _on_step(self) -> bool:
        # Check if any environment in the vectorized env finished an episode
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        if dones is None or infos is None:
            return True

        for i, done in enumerate(dones):
            if done and i < len(infos):
                info = infos[i]
                ep_info = info.get("episode")

                stockout_days = info.get("stockout_days", 0)
                total_orders = info.get("total_orders", 0)
                day = info.get("day", 90)
                stockout_rate = stockout_days / max(day, 1)

                self.episode_stockout_rates.append(stockout_rate)
                self.episode_order_counts.append(total_orders)

                if ep_info:
                    self.episode_rewards.append(ep_info["r"])
                    self.episode_lengths.append(ep_info["l"])

        return True

    def _on_rollout_end(self) -> None:
        """Log aggregated metrics at the end of each rollout collection."""
        try:
            import wandb

            if not wandb.run:
                return

            metrics = {}
            if self.episode_rewards:
                metrics["rollout/mean_reward"] = np.mean(self.episode_rewards[-10:])
            if self.episode_stockout_rates:
                metrics["procurement/stockout_rate"] = np.mean(
                    self.episode_stockout_rates[-10:]
                )
            if self.episode_order_counts:
                metrics["procurement/avg_orders_per_episode"] = np.mean(
                    self.episode_order_counts[-10:]
                )

            if metrics:
                wandb.log(metrics, step=self.num_timesteps)

        except ImportError:
            pass


class EvalMetricsCallback(BaseCallback):
    """
    Lightweight callback that collects metrics without W&B dependency.
    Used for local evaluation and baseline comparison.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_stockout_rates = []
        self.episode_order_counts = []
        self.episode_costs = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        if dones is None or infos is None:
            return True

        for i, done in enumerate(dones):
            if done and i < len(infos):
                info = infos[i]
                stockout_days = info.get("stockout_days", 0)
                day = info.get("day", 90)

                self.episode_stockout_rates.append(stockout_days / max(day, 1))
                self.episode_order_counts.append(info.get("total_orders", 0))

                ep_info = info.get("episode")
                if ep_info:
                    self.episode_rewards.append(ep_info["r"])

        return True

    def get_summary(self) -> dict:
        return {
            "mean_reward": np.mean(self.episode_rewards) if self.episode_rewards else 0,
            "std_reward": np.std(self.episode_rewards) if self.episode_rewards else 0,
            "mean_stockout_rate": (
                np.mean(self.episode_stockout_rates)
                if self.episode_stockout_rates
                else 0
            ),
            "mean_orders": (
                np.mean(self.episode_order_counts) if self.episode_order_counts else 0
            ),
            "n_episodes": len(self.episode_rewards),
        }
