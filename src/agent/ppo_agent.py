"""PPO Agent for Geometry Dash."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from gymnasium import Env
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from src.agent.network import GDFeatureExtractor
from src.config.loader import Config

logger = logging.getLogger(__name__)


class GDAgent:
    """
    PPO Agent wrapper for Geometry Dash training and evaluation.

    Handles model creation, training, saving/loading, and evaluation.
    """

    def __init__(self, env: Env, config: Config):
        """
        Initialize the agent.

        Args:
            env: Gymnasium environment
            config: Configuration object
        """
        self.env = env
        self.config = config
        self.model: Optional[PPO] = None
        self.device = self._get_device()

        logger.info(f"Initialized GDAgent with device: {self.device}")

    def _get_device(self) -> str:
        """
        Determine the device to use (cuda or cpu).

        Returns:
            Device string ('cuda' or 'cpu')
        """
        if torch.cuda.is_available():
            device = "cuda"
            logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            device = "cpu"
            logger.info("CUDA not available, using CPU")

        return device

    def build_model(self) -> PPO:
        """
        Build PPO model with custom feature extractor.

        Returns:
            Configured PPO model
        """
        training_config = self.config.training
        logging_config = self.config.logging

        # Policy kwargs with custom feature extractor
        policy_kwargs = {
            "features_extractor_class": GDFeatureExtractor,
            "features_extractor_kwargs": {"features_dim": 512},
            "normalize_images": False,  # Already normalized in preprocessing
        }

        # Create PPO model
        self.model = PPO(
            policy="CnnPolicy",
            env=self.env,
            learning_rate=training_config.learning_rate,
            n_steps=training_config.n_steps,
            batch_size=training_config.batch_size,
            n_epochs=training_config.n_epochs,
            gamma=training_config.gamma,
            gae_lambda=0.95,
            clip_range=training_config.clip_range,
            clip_range_vf=None,
            normalize_advantage=True,
            ent_coef=training_config.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            use_sde=False,
            sde_sample_freq=-1,
            target_kl=None,
            tensorboard_log=logging_config.log_dir,
            policy_kwargs=policy_kwargs,
            verbose=1,
            seed=None,
            device=self.device,
        )

        logger.info(
            f"Built PPO model with parameters: "
            f"lr={training_config.learning_rate}, "
            f"n_steps={training_config.n_steps}, "
            f"batch_size={training_config.batch_size}, "
            f"n_epochs={training_config.n_epochs}, "
            f"gamma={training_config.gamma}, "
            f"clip_range={training_config.clip_range}, "
            f"ent_coef={training_config.ent_coef}"
        )

        return self.model

    def train(
        self, total_timesteps: int, callbacks: Optional[List[BaseCallback]] = None
    ) -> None:
        """
        Train the agent.

        Args:
            total_timesteps: Total number of timesteps to train
            callbacks: List of callbacks for training
        """
        if self.model is None:
            raise RuntimeError("Model not built. Call build_model() first.")

        logger.info(f"Starting training for {total_timesteps} timesteps")

        try:
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks,
                log_interval=10,
                progress_bar=True,
            )
            logger.info("Training completed successfully")
        except KeyboardInterrupt:
            logger.warning("Training interrupted by user")
            raise
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            raise

    def save(self, path: str) -> None:
        """
        Save the model to disk.

        Args:
            path: Path to save the model (without extension)
        """
        if self.model is None:
            raise RuntimeError("No model to save")

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        self.model.save(str(save_path))
        logger.info(f"Model saved to {save_path}.zip")

    def load(self, path: str) -> None:
        """
        Load a model from disk.

        Args:
            path: Path to the saved model (without extension)
        """
        load_path = Path(path)

        if not load_path.with_suffix(".zip").exists():
            raise FileNotFoundError(f"Model not found at {load_path}.zip")

        self.model = PPO.load(str(load_path), env=self.env, device=self.device)
        logger.info(f"Model loaded from {load_path}.zip")

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> int:
        """
        Predict action for given observation.

        Args:
            obs: Observation array
            deterministic: Whether to use deterministic policy

        Returns:
            Predicted action
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call build_model() or load() first.")

        action, _ = self.model.predict(obs, deterministic=deterministic)
        return int(action)

    def evaluate(
        self, env: Env, n_episodes: int = 10, deterministic: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate the agent on the environment.

        Args:
            env: Environment to evaluate on
            n_episodes: Number of episodes to run
            deterministic: Whether to use deterministic policy

        Returns:
            Dictionary with evaluation metrics:
                - mean_reward: Mean episode reward
                - std_reward: Standard deviation of episode rewards
                - mean_progress: Mean max progress percentage
                - std_progress: Standard deviation of max progress
                - completion_rate: Percentage of completed levels
                - mean_steps: Mean episode length
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call build_model() or load() first.")

        logger.info(f"Evaluating agent for {n_episodes} episodes")

        episode_rewards = []
        episode_progresses = []
        episode_steps = []
        completions = 0

        for episode in range(n_episodes):
            obs, info = env.reset()
            done = False
            episode_reward = 0.0
            max_progress = 0.0
            steps = 0

            while not done:
                action = self.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                episode_reward += reward
                max_progress = max(max_progress, info.get("progress", 0.0))
                steps += 1

            episode_rewards.append(episode_reward)
            episode_progresses.append(max_progress)
            episode_steps.append(steps)

            if max_progress >= 100.0:
                completions += 1

            logger.debug(
                f"Episode {episode + 1}/{n_episodes}: "
                f"reward={episode_reward:.2f}, "
                f"progress={max_progress:.1f}%, "
                f"steps={steps}"
            )

        results = {
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "mean_progress": float(np.mean(episode_progresses)),
            "std_progress": float(np.std(episode_progresses)),
            "completion_rate": float(completions / n_episodes * 100),
            "mean_steps": float(np.mean(episode_steps)),
        }

        logger.info(
            f"Evaluation results: "
            f"mean_reward={results['mean_reward']:.2f}±{results['std_reward']:.2f}, "
            f"mean_progress={results['mean_progress']:.1f}±{results['std_progress']:.1f}%, "
            f"completion_rate={results['completion_rate']:.1f}%, "
            f"mean_steps={results['mean_steps']:.0f}"
        )

        return results
