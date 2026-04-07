"""Unit tests for RewardCalculator."""

import pytest
from src.config.loader import Config


class TestRewardCalculator:
    """Test suite for RewardCalculator."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        from unittest.mock import Mock

        config = Mock(spec=Config)
        config.env = Mock()
        config.env.reward_alive = 0.1
        config.env.reward_progress = 1.0
        config.env.reward_checkpoint = 10.0
        config.env.reward_completion = 100.0
        config.env.penalty_death = -10.0
        config.env.penalty_idle = -0.1
        config.env.idle_threshold = 200

        return config

    @pytest.fixture
    def calculator(self, config):
        """Create RewardCalculator instance."""
        from src.env.reward import RewardCalculator

        return RewardCalculator(config)

    def test_init(self, calculator):
        """Test RewardCalculator initialization."""
        assert calculator.reward_alive == 0.1
        assert calculator.reward_progress == 1.0
        assert calculator.penalty_death == -10.0

    def test_alive_reward(self, calculator):
        """Test reward for staying alive."""
        prev_state = {"progress": 0.0}
        curr_state = {"progress": 0.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=False)

        assert components["alive"] == 0.1
        assert components["death"] == 0.0

    def test_death_penalty(self, calculator):
        """Test penalty for dying."""
        prev_state = {"progress": 50.0}
        curr_state = {"progress": 50.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=True)

        assert components["death"] == -10.0
        assert components["alive"] == 0.0

    def test_progress_reward(self, calculator):
        """Test reward for forward progress."""
        prev_state = {"progress": 10.0}
        curr_state = {"progress": 15.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=False)

        # Progress delta: 5.0, scaled by 1.0
        assert components["progress"] == 5.0
        assert calculator.get_best_progress() == 15.0

    def test_no_reward_for_backward_movement(self, calculator):
        """Test no reward for moving backward."""
        # First move forward
        calculator.calculate({"progress": 0.0}, {"progress": 20.0}, is_dead=False)

        # Then move backward
        prev_state = {"progress": 20.0}
        curr_state = {"progress": 15.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=False)

        assert components["progress"] == 0.0
        assert calculator.get_best_progress() == 20.0  # Best progress unchanged

    def test_checkpoint_bonus(self, calculator):
        """Test checkpoint bonus at 10% intervals."""
        # Progress to 9%
        calculator.calculate({"progress": 0.0}, {"progress": 9.0}, is_dead=False)

        # Cross 10% threshold
        prev_state = {"progress": 9.0}
        curr_state = {"progress": 11.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=False)

        assert components["checkpoint"] == 10.0

    def test_multiple_checkpoints(self, calculator):
        """Test multiple checkpoint bonuses."""
        # Jump from 5% to 25% (crosses 10% and 20%)
        prev_state = {"progress": 5.0}
        curr_state = {"progress": 15.0}

        reward1, components1 = calculator.calculate(
            prev_state, curr_state, is_dead=False
        )
        assert components1["checkpoint"] == 10.0

        # Continue to 25%
        prev_state = {"progress": 15.0}
        curr_state = {"progress": 25.0}

        reward2, components2 = calculator.calculate(
            prev_state, curr_state, is_dead=False
        )
        assert components2["checkpoint"] == 10.0

    def test_completion_bonus(self, calculator):
        """Test completion bonus at 100%."""
        prev_state = {"progress": 99.0}
        curr_state = {"progress": 100.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=False)

        assert components["completion"] == 100.0

    def test_idle_penalty(self, calculator):
        """Test penalty for idle behavior."""
        # Simulate 201 steps without progress
        for _ in range(201):
            reward, components = calculator.calculate(
                {"progress": 10.0}, {"progress": 10.0}, is_dead=False
            )

        # Should have idle penalty
        assert components["idle"] == -0.1

    def test_reset(self, calculator):
        """Test resetting calculator state."""
        # Make some progress
        calculator.calculate({"progress": 0.0}, {"progress": 50.0}, is_dead=False)

        assert calculator.get_best_progress() == 50.0

        # Reset
        calculator.reset()

        assert calculator.get_best_progress() == 0.0
        assert calculator._last_checkpoint == 0
        assert calculator._idle_steps == 0

    def test_death_at_zero_progress(self, calculator):
        """Test death penalty at start of level."""
        prev_state = {"progress": 0.0}
        curr_state = {"progress": 0.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=True)

        assert components["death"] == -10.0
        assert reward == -10.0  # Only death penalty

    def test_death_at_completion(self, calculator):
        """Test death at 100% (shouldn't happen but test edge case)."""
        prev_state = {"progress": 100.0}
        curr_state = {"progress": 100.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=True)

        assert components["death"] == -10.0
        assert components["completion"] == 100.0

    def test_combined_rewards(self, calculator):
        """Test multiple reward components together."""
        # Progress from 9% to 11% while alive (crosses checkpoint)
        prev_state = {"progress": 9.0}
        curr_state = {"progress": 11.0}

        reward, components = calculator.calculate(prev_state, curr_state, is_dead=False)

        # Should have: alive + progress + checkpoint
        assert components["alive"] == 0.1
        assert components["progress"] == 2.0  # 11 - 9
        assert components["checkpoint"] == 10.0

        total = 0.1 + 2.0 + 10.0
        assert abs(reward - total) < 0.001
