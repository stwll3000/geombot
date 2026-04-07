"""Reward calculation system for Geometry Dash environment."""

import logging
from typing import Dict, Tuple, Any
from src.config.loader import Config


logger = logging.getLogger(__name__)


class RewardCalculator:
    """Calculates rewards based on game state changes."""

    def __init__(self, config: Config) -> None:
        """Initialize RewardCalculator.

        Args:
            config: Configuration object
        """
        self.config = config

        # Reward parameters
        self.reward_alive = config.env.reward_alive
        self.reward_progress = config.env.reward_progress
        self.reward_checkpoint = config.env.reward_checkpoint
        self.reward_completion = config.env.reward_completion
        self.penalty_death = config.env.penalty_death
        self.penalty_idle = config.env.penalty_idle
        self.idle_threshold = config.env.idle_threshold

        # State tracking
        self._best_progress = 0.0
        self._last_checkpoint = 0
        self._idle_steps = 0
        self._last_progress = 0.0

        logger.info(
            f"Initialized RewardCalculator: "
            f"alive={self.reward_alive}, progress={self.reward_progress}, "
            f"checkpoint={self.reward_checkpoint}, death={self.penalty_death}"
        )

    def calculate(
        self,
        prev_state: Dict[str, Any],
        curr_state: Dict[str, Any],
        is_dead: bool,
    ) -> Tuple[float, Dict[str, float]]:
        """Calculate reward based on state transition.

        Args:
            prev_state: Previous game state
            curr_state: Current game state
            is_dead: Whether player died

        Returns:
            Tuple of (total_reward, reward_components)
        """
        components = {
            "alive": 0.0,
            "progress": 0.0,
            "checkpoint": 0.0,
            "completion": 0.0,
            "death": 0.0,
            "idle": 0.0,
        }

        current_progress = curr_state.get("progress", 0.0)

        # Reward for staying alive
        if not is_dead:
            components["alive"] = self.reward_alive

        # Death penalty
        if is_dead:
            components["death"] = self.penalty_death
            logger.debug(f"Death penalty applied: {self.penalty_death}")

        # Progress reward (only for forward movement)
        if current_progress > self._best_progress:
            delta_progress = current_progress - self._best_progress
            components["progress"] = delta_progress * self.reward_progress
            self._best_progress = current_progress
            self._idle_steps = 0  # Reset idle counter
            logger.debug(
                f"Progress reward: {components['progress']:.3f} (progress: {current_progress:.1f}%)"
            )
        else:
            # Track idle steps
            if abs(current_progress - self._last_progress) < 0.1:
                self._idle_steps += 1
            else:
                self._idle_steps = 0

        self._last_progress = current_progress

        # Checkpoint bonus (every 10%)
        current_checkpoint = int(current_progress // 10)
        if current_checkpoint > self._last_checkpoint:
            components["checkpoint"] = self.reward_checkpoint
            self._last_checkpoint = current_checkpoint
            logger.info(f"Checkpoint reached: {current_checkpoint * 10}%")

        # Completion bonus
        if current_progress >= 100.0:
            components["completion"] = self.reward_completion
            logger.info("Level completed!")

        # Idle penalty
        if self._idle_steps > self.idle_threshold:
            components["idle"] = self.penalty_idle
            logger.debug(
                f"Idle penalty applied: {self._idle_steps} steps without progress"
            )

        # Calculate total reward
        total_reward = sum(components.values())

        return total_reward, components

    def reset(self) -> None:
        """Reset reward calculator state."""
        self._best_progress = 0.0
        self._last_checkpoint = 0
        self._idle_steps = 0
        self._last_progress = 0.0
        logger.debug("RewardCalculator reset")

    def get_best_progress(self) -> float:
        """Get best progress achieved in current episode.

        Returns:
            Best progress percentage
        """
        return self._best_progress

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"RewardCalculator("
            f"best_progress={self._best_progress:.1f}%, "
            f"checkpoint={self._last_checkpoint}, "
            f"idle_steps={self._idle_steps})"
        )
