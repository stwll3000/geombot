"""Training callbacks for PPO agent."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm

logger = logging.getLogger(__name__)


class CheckpointCallback(BaseCallback):
    """
    Callback for saving model checkpoints during training.

    Saves model every N steps and keeps only the last K checkpoints.
    """

    def __init__(
        self,
        save_freq: int,
        save_path: str,
        name_prefix: str = "model",
        max_checkpoints: int = 5,
        verbose: int = 0,
    ):
        """
        Initialize the checkpoint callback.

        Args:
            save_freq: Save checkpoint every N steps
            save_path: Directory to save checkpoints
            name_prefix: Prefix for checkpoint filenames
            max_checkpoints: Maximum number of checkpoints to keep
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = Path(save_path)
        self.name_prefix = name_prefix
        self.max_checkpoints = max_checkpoints
        self.checkpoints = []

        # Create save directory
        self.save_path.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Initialized CheckpointCallback: "
            f"save_freq={save_freq}, "
            f"save_path={save_path}, "
            f"max_checkpoints={max_checkpoints}"
        )

    def _on_step(self) -> bool:
        """
        Called at each step.

        Returns:
            True to continue training
        """
        if self.n_calls % self.save_freq == 0:
            checkpoint_path = (
                self.save_path / f"{self.name_prefix}_{self.num_timesteps}"
            )
            self.model.save(str(checkpoint_path))
            self.checkpoints.append(checkpoint_path.with_suffix(".zip"))

            logger.info(f"Saved checkpoint: {checkpoint_path}.zip")

            # Remove old checkpoints if exceeding max_checkpoints
            if len(self.checkpoints) > self.max_checkpoints:
                old_checkpoint = self.checkpoints.pop(0)
                if old_checkpoint.exists():
                    old_checkpoint.unlink()
                    logger.debug(f"Removed old checkpoint: {old_checkpoint}")

        return True


class ProgressCallback(BaseCallback):
    """
    Callback for logging training progress to TensorBoard and console.

    Logs episode metrics and displays progress bar.
    """

    def __init__(self, log_freq: int = 1000, verbose: int = 1):
        """
        Initialize the progress callback.

        Args:
            log_freq: Log metrics every N steps
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.log_freq = log_freq
        self.progress_bar: Optional[tqdm] = None

        # Episode tracking
        self.episode_rewards = []
        self.episode_progresses = []
        self.episode_lengths = []
        self.episode_completions = []

        # Reward components tracking
        self.reward_components = {
            "alive": [],
            "progress": [],
            "checkpoint": [],
            "completion": [],
            "death": [],
            "idle": [],
        }

        logger.info(f"Initialized ProgressCallback: log_freq={log_freq}")

    def _on_training_start(self) -> None:
        """Called at the beginning of training."""
        self.progress_bar = tqdm(
            total=self.model.num_timesteps, desc="Training", unit="steps"
        )

    def _on_step(self) -> bool:
        """
        Called at each step.

        Returns:
            True to continue training
        """
        # Update progress bar
        if self.progress_bar is not None:
            self.progress_bar.update(1)

        # Collect episode data
        if len(self.model.ep_info_buffer) > 0:
            for ep_info in self.model.ep_info_buffer:
                self.episode_rewards.append(ep_info["r"])
                self.episode_lengths.append(ep_info["l"])

                # Extract custom info if available
                if "progress" in ep_info:
                    self.episode_progresses.append(ep_info["progress"])
                    self.episode_completions.append(
                        1 if ep_info["progress"] >= 100.0 else 0
                    )

                # Extract reward components if available
                for component in self.reward_components.keys():
                    if f"reward_{component}" in ep_info:
                        self.reward_components[component].append(
                            ep_info[f"reward_{component}"]
                        )

        # Log metrics
        if self.n_calls % self.log_freq == 0 and len(self.episode_rewards) > 0:
            self._log_metrics()

        return True

    def _log_metrics(self) -> None:
        """Log metrics to TensorBoard and console."""
        # Calculate statistics
        mean_reward = np.mean(self.episode_rewards)
        mean_length = np.mean(self.episode_lengths)

        # Log to TensorBoard
        self.logger.record("train/mean_episode_reward", mean_reward)
        self.logger.record("train/mean_episode_length", mean_length)

        if len(self.episode_progresses) > 0:
            mean_progress = np.mean(self.episode_progresses)
            self.logger.record("train/mean_progress_percent", mean_progress)

        if len(self.episode_completions) > 0:
            completion_rate = np.mean(self.episode_completions) * 100
            self.logger.record("train/completion_rate", completion_rate)

        # Log reward components
        for component, values in self.reward_components.items():
            if len(values) > 0:
                self.logger.record(f"train/reward_{component}", np.mean(values))

        # Console output
        if self.verbose > 0:
            logger.info(
                f"Step {self.num_timesteps}: "
                f"mean_reward={mean_reward:.2f}, "
                f"mean_length={mean_length:.0f}"
            )

            if len(self.episode_progresses) > 0:
                logger.info(f"  mean_progress={np.mean(self.episode_progresses):.1f}%")

        # Clear buffers
        self.episode_rewards.clear()
        self.episode_progresses.clear()
        self.episode_lengths.clear()
        self.episode_completions.clear()
        for component in self.reward_components.keys():
            self.reward_components[component].clear()

    def _on_training_end(self) -> None:
        """Called at the end of training."""
        if self.progress_bar is not None:
            self.progress_bar.close()


class EarlyStoppingCallback(BaseCallback):
    """
    Callback for early stopping if progress plateaus.

    Stops training if mean progress doesn't improve for N steps.
    """

    def __init__(
        self,
        check_freq: int = 10000,
        patience_steps: int = 500000,
        min_improvement: float = 1.0,
        verbose: int = 1,
    ):
        """
        Initialize the early stopping callback.

        Args:
            check_freq: Check progress every N steps
            patience_steps: Stop if no improvement for N steps
            min_improvement: Minimum improvement percentage to reset patience
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.check_freq = check_freq
        self.patience_steps = patience_steps
        self.min_improvement = min_improvement

        self.best_mean_progress = 0.0
        self.steps_without_improvement = 0
        self.episode_progresses = []

        logger.info(
            f"Initialized EarlyStoppingCallback: "
            f"patience_steps={patience_steps}, "
            f"min_improvement={min_improvement}%"
        )

    def _on_step(self) -> bool:
        """
        Called at each step.

        Returns:
            False to stop training, True to continue
        """
        # Collect episode progress
        if len(self.model.ep_info_buffer) > 0:
            for ep_info in self.model.ep_info_buffer:
                if "progress" in ep_info:
                    self.episode_progresses.append(ep_info["progress"])

        # Check for early stopping
        if self.n_calls % self.check_freq == 0 and len(self.episode_progresses) > 0:
            mean_progress = np.mean(self.episode_progresses)
            improvement = mean_progress - self.best_mean_progress

            if improvement >= self.min_improvement:
                self.best_mean_progress = mean_progress
                self.steps_without_improvement = 0
                logger.info(
                    f"Progress improved to {mean_progress:.1f}% (+{improvement:.1f}%)"
                )
            else:
                self.steps_without_improvement += self.check_freq
                logger.debug(
                    f"No improvement for {self.steps_without_improvement} steps "
                    f"(current: {mean_progress:.1f}%, best: {self.best_mean_progress:.1f}%)"
                )

            self.episode_progresses.clear()

            # Stop if patience exceeded
            if self.steps_without_improvement >= self.patience_steps:
                logger.warning(
                    f"Early stopping triggered: no improvement for "
                    f"{self.steps_without_improvement} steps"
                )
                return False

        return True


class BestModelCallback(BaseCallback):
    """
    Callback for saving the best model based on mean progress.

    Tracks the best performing model and saves it separately.
    """

    def __init__(
        self,
        check_freq: int = 10000,
        save_path: str = "checkpoints/best_model",
        verbose: int = 1,
    ):
        """
        Initialize the best model callback.

        Args:
            check_freq: Check performance every N steps
            save_path: Path to save the best model
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.check_freq = check_freq
        self.save_path = Path(save_path)
        self.best_mean_progress = -np.inf
        self.episode_progresses = []

        # Create save directory
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Initialized BestModelCallback: "
            f"check_freq={check_freq}, "
            f"save_path={save_path}"
        )

    def _on_step(self) -> bool:
        """
        Called at each step.

        Returns:
            True to continue training
        """
        # Collect episode progress
        if len(self.model.ep_info_buffer) > 0:
            for ep_info in self.model.ep_info_buffer:
                if "progress" in ep_info:
                    self.episode_progresses.append(ep_info["progress"])

        # Check if this is the best model
        if self.n_calls % self.check_freq == 0 and len(self.episode_progresses) > 0:
            mean_progress = np.mean(self.episode_progresses)

            if mean_progress > self.best_mean_progress:
                self.best_mean_progress = mean_progress
                self.model.save(str(self.save_path))

                logger.info(
                    f"New best model saved with mean_progress={mean_progress:.1f}% "
                    f"at step {self.num_timesteps}"
                )

            self.episode_progresses.clear()

        return True
