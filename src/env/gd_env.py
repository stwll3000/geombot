"""Gymnasium environment for Geometry Dash."""

import logging
import time
from typing import Optional, Tuple, Dict, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.config.loader import Config
from src.capture.window import GameWindow, WindowNotFoundError
from src.capture.screen import ScreenCapture
from src.capture.preprocessor import FramePreprocessor, FrameStack
from src.capture.state_detector import StateDetector
from src.capture.memory_reader import GDMemoryReader, VisionBasedReader, PYMEM_AVAILABLE
from src.env.reward import RewardCalculator
from src.env.input_controller import InputController


logger = logging.getLogger(__name__)


class GeometryDashEnv(gym.Env):
    """Gymnasium environment for Geometry Dash."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        config: Config,
        render_mode: Optional[str] = None,
        use_memory_reader: bool = True,
    ) -> None:
        """Initialize Geometry Dash environment.

        Args:
            config: Configuration object
            render_mode: Render mode ('human', 'rgb_array', or None)
            use_memory_reader: Whether to use memory reader (if available)
        """
        super().__init__()

        self.config = config
        self.render_mode = render_mode

        # Define observation and action spaces
        obs_shape = (
            config.capture.obs_height,
            config.capture.obs_width,
            config.capture.frame_stack,
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=obs_shape,
            dtype=np.float32,
        )

        # Action space: 0 = nothing, 1 = jump/press
        self.action_space = spaces.Discrete(2)

        # Initialize components
        self.window = GameWindow(title=config.game.window_title)
        self.capture: Optional[ScreenCapture] = None
        self.preprocessor = FramePreprocessor(
            target_width=config.capture.obs_width,
            target_height=config.capture.obs_height,
            grayscale=config.capture.grayscale,
            normalize=True,
            crop_region=tuple(config.capture.crop_region.values())
            if hasattr(config.capture, "crop_region")
            else None,
        )
        self.frame_stack = FrameStack(n_frames=config.capture.frame_stack)
        self.state_detector = StateDetector(
            death_color_rgb=tuple(config.game.death_color_rgb),
            player_color_rgb=tuple(config.game.player_color_rgb),
        )
        self.reward_calculator = RewardCalculator(config)
        self.input_controller = InputController()

        # Memory reader (optional)
        self.memory_reader: Optional[Any] = None
        if use_memory_reader and PYMEM_AVAILABLE:
            try:
                self.memory_reader = GDMemoryReader()
                logger.info("Memory reader initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize memory reader: {e}")
                self.memory_reader = VisionBasedReader(self.state_detector)
        else:
            self.memory_reader = VisionBasedReader(self.state_detector)

        # Episode state
        self._episode_steps = 0
        self._episode_start_time = 0.0
        self._last_frame: Optional[np.ndarray] = None
        self._current_raw_frame: Optional[np.ndarray] = None

        logger.info(
            f"Initialized GeometryDashEnv with observation space: {self.observation_space.shape}"
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment.

        Args:
            seed: Random seed
            options: Additional options

        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)

        logger.info("Resetting environment")

        # Find game window
        try:
            self.window.find_window()
            self.window.focus_window()
        except WindowNotFoundError as e:
            logger.error(f"Game window not found: {e}")
            raise

        # Initialize screen capture if not already done
        if self.capture is None:
            window_rect = self.window.get_client_rect()
            self.capture = ScreenCapture(backend="dxcam", region=window_rect)
            self.capture.start()

        # Attach memory reader
        if self.memory_reader is not None and not isinstance(
            self.memory_reader, VisionBasedReader
        ):
            try:
                pid = self.window.get_process_handle()
                self.memory_reader.attach(pid)
            except Exception as e:
                logger.warning(f"Failed to attach memory reader: {e}")

        # Restart level
        self.input_controller.restart_level()
        time.sleep(1.0)  # Wait for level to restart

        # Reset components
        self.reward_calculator.reset()
        self.state_detector.reset()

        # Capture initial frame
        initial_frame = self._capture_and_preprocess()
        if initial_frame is None:
            raise RuntimeError("Failed to capture initial frame")

        # Initialize frame stack
        obs = self.frame_stack.reset(initial_frame)

        # Reset episode state
        self._episode_steps = 0
        self._episode_start_time = time.time()

        info = self._get_info()

        logger.info("Environment reset complete")
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment.

        Args:
            action: Action to take (0 or 1)

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Apply action
        self.input_controller.apply_action(action)

        # Perform action repeat (frame skip)
        for _ in range(self.config.env.action_repeat):
            time.sleep(1.0 / self.config.capture.fps_target)

        # Capture and preprocess frame
        processed_frame = self._capture_and_preprocess()
        if processed_frame is None:
            logger.warning("Failed to capture frame, using last frame")
            processed_frame = (
                self._last_frame
                if self._last_frame is not None
                else np.zeros(
                    (self.config.capture.obs_height, self.config.capture.obs_width),
                    dtype=np.float32,
                )
            )

        # Update frame stack
        obs = self.frame_stack.push(processed_frame)

        # Get game state
        game_state = self._get_game_state()

        # Calculate reward
        prev_state = getattr(self, "_prev_state", {})
        reward, reward_components = self.reward_calculator.calculate(
            prev_state, game_state, game_state.get("is_dead", False)
        )
        self._prev_state = game_state

        # Check termination conditions
        terminated = game_state.get("is_dead", False)
        truncated = self._episode_steps >= self.config.env.max_steps_per_episode

        # Update episode state
        self._episode_steps += 1

        # Get info
        info = self._get_info()
        info["reward_components"] = reward_components
        info["game_state"] = game_state

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """Render the environment.

        Returns:
            RGB array if render_mode is 'rgb_array', None otherwise
        """
        if self.render_mode is None:
            return None

        if self._current_raw_frame is None:
            return None

        if self.render_mode == "rgb_array":
            return self._current_raw_frame
        elif self.render_mode == "human":
            # Visualize with detections
            import cv2

            vis_frame = self.state_detector.visualize(self._current_raw_frame)
            cv2.imshow("Geometry Dash", vis_frame)
            cv2.waitKey(1)
            return vis_frame

        return None

    def close(self) -> None:
        """Clean up resources."""
        logger.info("Closing environment")

        if self.capture is not None:
            self.capture.stop()

        if self.memory_reader is not None:
            self.memory_reader.detach()

        if self.render_mode == "human":
            import cv2

            cv2.destroyAllWindows()

        logger.info("Environment closed")

    def _capture_and_preprocess(self) -> Optional[np.ndarray]:
        """Capture and preprocess a frame.

        Returns:
            Preprocessed frame or None if capture failed
        """
        if self.capture is None:
            return None

        # Capture raw frame
        raw_frame = self.capture.grab()
        if raw_frame is None:
            return None

        self._current_raw_frame = raw_frame

        # Preprocess
        processed = self.preprocessor.preprocess(raw_frame)
        self._last_frame = processed

        return processed

    def _get_game_state(self) -> Dict[str, Any]:
        """Get current game state.

        Returns:
            Dictionary with game state
        """
        if self.memory_reader is None:
            return {}

        # Try memory reader first
        if isinstance(self.memory_reader, VisionBasedReader):
            if self._current_raw_frame is not None:
                return self.memory_reader.get_game_state(self._current_raw_frame)
        else:
            try:
                return self.memory_reader.get_game_state()
            except Exception as e:
                logger.warning(f"Memory reader failed, falling back to vision: {e}")
                if self._current_raw_frame is not None:
                    return VisionBasedReader(self.state_detector).get_game_state(
                        self._current_raw_frame
                    )

        return {}

    def _get_info(self) -> Dict[str, Any]:
        """Get info dictionary.

        Returns:
            Info dictionary
        """
        game_state = self._get_game_state()

        # Calculate FPS
        elapsed = time.time() - self._episode_start_time
        fps = self._episode_steps / elapsed if elapsed > 0 else 0.0

        info = {
            "progress": game_state.get("progress", 0.0),
            "player_mode": game_state.get("mode", "unknown"),
            "player_pos": (game_state.get("x", 0), game_state.get("y", 0)),
            "steps": self._episode_steps,
            "fps": fps,
        }

        return info

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"GeometryDashEnv("
            f"obs_space={self.observation_space.shape}, "
            f"action_space={self.action_space.n}, "
            f"render_mode={self.render_mode})"
        )
