"""Unit tests for GeometryDashEnv."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock


@pytest.fixture
def mock_config():
    """Create mock configuration."""
    config = Mock()

    # Capture config
    config.capture = Mock()
    config.capture.obs_width = 84
    config.capture.obs_height = 84
    config.capture.frame_stack = 4
    config.capture.grayscale = True
    config.capture.fps_target = 60

    # Game config
    config.game = Mock()
    config.game.window_title = "Geometry Dash"
    config.game.death_color_rgb = [255, 0, 0]
    config.game.player_color_rgb = [0, 255, 255]

    # Env config
    config.env = Mock()
    config.env.max_steps_per_episode = 1000
    config.env.action_repeat = 4
    config.env.reward_alive = 0.1
    config.env.reward_progress = 1.0
    config.env.reward_checkpoint = 10.0
    config.env.reward_completion = 100.0
    config.env.penalty_death = -10.0
    config.env.penalty_idle = -0.1
    config.env.idle_threshold = 200

    return config


class TestGeometryDashEnv:
    """Test suite for GeometryDashEnv."""

    @patch("src.env.gd_env.GameWindow")
    @patch("src.env.gd_env.ScreenCapture")
    @patch("src.env.gd_env.InputController")
    def test_init(self, mock_input, mock_capture, mock_window, mock_config):
        """Test environment initialization."""
        from src.env.gd_env import GeometryDashEnv

        env = GeometryDashEnv(mock_config, render_mode=None, use_memory_reader=False)

        assert env.observation_space.shape == (84, 84, 4)
        assert env.action_space.n == 2
        assert env.render_mode is None

    @patch("src.env.gd_env.GameWindow")
    @patch("src.env.gd_env.ScreenCapture")
    @patch("src.env.gd_env.InputController")
    def test_reset_returns_correct_shape(
        self, mock_input, mock_capture, mock_window, mock_config
    ):
        """Test that reset returns correct observation shape."""
        from src.env.gd_env import GeometryDashEnv

        # Mock window finding
        mock_window_instance = Mock()
        mock_window.return_value = mock_window_instance
        mock_window_instance.get_client_rect.return_value = (0, 0, 800, 600)

        # Mock screen capture
        mock_capture_instance = Mock()
        mock_capture.return_value = mock_capture_instance
        mock_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        mock_capture_instance.grab.return_value = mock_frame

        env = GeometryDashEnv(mock_config, use_memory_reader=False)
        obs, info = env.reset()

        assert obs.shape == (84, 84, 4)
        assert obs.dtype == np.float32
        assert "progress" in info
        assert "steps" in info

    @patch("src.env.gd_env.GameWindow")
    @patch("src.env.gd_env.ScreenCapture")
    @patch("src.env.gd_env.InputController")
    def test_step_action_0_no_input(
        self, mock_input, mock_capture, mock_window, mock_config
    ):
        """Test that action 0 doesn't trigger input."""
        from src.env.gd_env import GeometryDashEnv

        # Setup mocks
        mock_window_instance = Mock()
        mock_window.return_value = mock_window_instance
        mock_window_instance.get_client_rect.return_value = (0, 0, 800, 600)

        mock_capture_instance = Mock()
        mock_capture.return_value = mock_capture_instance
        mock_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        mock_capture_instance.grab.return_value = mock_frame

        mock_input_instance = Mock()
        mock_input.return_value = mock_input_instance

        env = GeometryDashEnv(mock_config, use_memory_reader=False)
        env.reset()

        # Take action 0
        env.step(0)

        # Check that apply_action was called with 0
        mock_input_instance.apply_action.assert_called_with(0)

    @patch("src.env.gd_env.GameWindow")
    @patch("src.env.gd_env.ScreenCapture")
    @patch("src.env.gd_env.InputController")
    def test_step_death_terminates(
        self, mock_input, mock_capture, mock_window, mock_config
    ):
        """Test that death causes termination."""
        from src.env.gd_env import GeometryDashEnv

        # Setup mocks
        mock_window_instance = Mock()
        mock_window.return_value = mock_window_instance
        mock_window_instance.get_client_rect.return_value = (0, 0, 800, 600)

        mock_capture_instance = Mock()
        mock_capture.return_value = mock_capture_instance
        mock_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        mock_capture_instance.grab.return_value = mock_frame

        env = GeometryDashEnv(mock_config, use_memory_reader=False)
        env.reset()

        # Mock death detection
        with patch.object(env.state_detector, "is_dead", return_value=True):
            obs, reward, terminated, truncated, info = env.step(1)

        assert terminated is True

    @patch("src.env.gd_env.GameWindow")
    @patch("src.env.gd_env.ScreenCapture")
    @patch("src.env.gd_env.InputController")
    def test_observation_space_valid(
        self, mock_input, mock_capture, mock_window, mock_config
    ):
        """Test that observations are within observation space."""
        from src.env.gd_env import GeometryDashEnv

        # Setup mocks
        mock_window_instance = Mock()
        mock_window.return_value = mock_window_instance
        mock_window_instance.get_client_rect.return_value = (0, 0, 800, 600)

        mock_capture_instance = Mock()
        mock_capture.return_value = mock_capture_instance
        mock_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        mock_capture_instance.grab.return_value = mock_frame

        env = GeometryDashEnv(mock_config, use_memory_reader=False)
        obs, _ = env.reset()

        # Check observation is in valid range
        assert obs.min() >= 0.0
        assert obs.max() <= 1.0
        assert env.observation_space.contains(obs)

    @patch("src.env.gd_env.GameWindow")
    @patch("src.env.gd_env.ScreenCapture")
    @patch("src.env.gd_env.InputController")
    def test_action_space_valid(
        self, mock_input, mock_capture, mock_window, mock_config
    ):
        """Test that action space contains exactly 2 actions."""
        from src.env.gd_env import GeometryDashEnv

        env = GeometryDashEnv(mock_config, use_memory_reader=False)

        assert env.action_space.n == 2
        assert env.action_space.contains(0)
        assert env.action_space.contains(1)
        assert not env.action_space.contains(2)

    @patch("src.env.gd_env.GameWindow")
    @patch("src.env.gd_env.ScreenCapture")
    @patch("src.env.gd_env.InputController")
    def test_info_contains_required_keys(
        self, mock_input, mock_capture, mock_window, mock_config
    ):
        """Test that info dict contains required keys."""
        from src.env.gd_env import GeometryDashEnv

        # Setup mocks
        mock_window_instance = Mock()
        mock_window.return_value = mock_window_instance
        mock_window_instance.get_client_rect.return_value = (0, 0, 800, 600)

        mock_capture_instance = Mock()
        mock_capture.return_value = mock_capture_instance
        mock_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        mock_capture_instance.grab.return_value = mock_frame

        env = GeometryDashEnv(mock_config, use_memory_reader=False)
        _, info = env.reset()

        required_keys = ["progress", "player_mode", "player_pos", "steps", "fps"]
        for key in required_keys:
            assert key in info, f"Missing required key: {key}"
