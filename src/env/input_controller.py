"""Input controller for Geometry Dash."""

import logging
import time
from typing import Optional
from pynput.keyboard import Controller, Key


logger = logging.getLogger(__name__)


class InputController:
    """Controls keyboard input for Geometry Dash."""

    def __init__(self, action_delay: float = 1 / 60) -> None:
        """Initialize InputController.

        Args:
            action_delay: Minimum delay between actions in seconds
        """
        self.keyboard = Controller()
        self.action_delay = action_delay
        self._last_action_time = 0.0
        self._is_holding = False

        logger.info(f"Initialized InputController with delay: {action_delay:.4f}s")

    def press(self) -> None:
        """Press and immediately release space key (jump)."""
        self._wait_for_delay()

        try:
            self.keyboard.press(Key.space)
            self.keyboard.release(Key.space)
            logger.debug("Pressed space key")
        except Exception as e:
            logger.error(f"Failed to press key: {e}")

        self._last_action_time = time.time()

    def hold_press(self) -> None:
        """Hold space key pressed (for ship mode)."""
        if self._is_holding:
            return

        self._wait_for_delay()

        try:
            self.keyboard.press(Key.space)
            self._is_holding = True
            logger.debug("Holding space key")
        except Exception as e:
            logger.error(f"Failed to hold key: {e}")

        self._last_action_time = time.time()

    def release(self) -> None:
        """Release space key."""
        if not self._is_holding:
            return

        try:
            self.keyboard.release(Key.space)
            self._is_holding = False
            logger.debug("Released space key")
        except Exception as e:
            logger.error(f"Failed to release key: {e}")

    def apply_action(self, action: int) -> None:
        """Apply action to the game.

        Args:
            action: 0 = nothing, 1 = press/jump
        """
        if action == 0:
            # Do nothing (or release if holding)
            if self._is_holding:
                self.release()
        elif action == 1:
            # Press space
            self.press()
        else:
            logger.warning(f"Unknown action: {action}")

    def restart_level(self) -> None:
        """Restart the level by pressing space."""
        logger.info("Restarting level")

        # Press space to restart
        time.sleep(0.5)
        self.press()
        time.sleep(0.5)

    def navigate_to_level(self, level_name: str) -> None:
        """Navigate to a specific level (placeholder implementation).

        Args:
            level_name: Name of the level to navigate to
        """
        logger.warning(f"navigate_to_level not fully implemented: {level_name}")
        # This would require more complex navigation logic
        # For now, assume the level is already selected

    def _wait_for_delay(self) -> None:
        """Wait for minimum action delay."""
        elapsed = time.time() - self._last_action_time
        if elapsed < self.action_delay:
            time.sleep(self.action_delay - elapsed)

    def __repr__(self) -> str:
        """Return string representation."""
        return f"InputController(delay={self.action_delay:.4f}s, holding={self._is_holding})"


class DummyInputController:
    """Dummy input controller for testing without real keyboard input."""

    def __init__(self, action_delay: float = 1 / 60) -> None:
        """Initialize DummyInputController.

        Args:
            action_delay: Minimum delay between actions in seconds
        """
        self.action_delay = action_delay
        self._last_action_time = 0.0
        self._is_holding = False
        self._action_log = []

        logger.info("Initialized DummyInputController (no real input)")

    def press(self) -> None:
        """Simulate pressing space key."""
        self._wait_for_delay()
        self._action_log.append(("press", time.time()))
        logger.debug("Simulated press")
        self._last_action_time = time.time()

    def hold_press(self) -> None:
        """Simulate holding space key."""
        if self._is_holding:
            return

        self._wait_for_delay()
        self._action_log.append(("hold", time.time()))
        self._is_holding = True
        logger.debug("Simulated hold")
        self._last_action_time = time.time()

    def release(self) -> None:
        """Simulate releasing space key."""
        if not self._is_holding:
            return

        self._action_log.append(("release", time.time()))
        self._is_holding = False
        logger.debug("Simulated release")

    def apply_action(self, action: int) -> None:
        """Apply action (simulated).

        Args:
            action: 0 = nothing, 1 = press/jump
        """
        if action == 0:
            if self._is_holding:
                self.release()
        elif action == 1:
            self.press()

    def restart_level(self) -> None:
        """Simulate restarting level."""
        logger.info("Simulated restart")
        time.sleep(0.5)
        self.press()
        time.sleep(0.5)

    def navigate_to_level(self, level_name: str) -> None:
        """Simulate navigating to level.

        Args:
            level_name: Name of the level
        """
        logger.info(f"Simulated navigation to: {level_name}")

    def get_action_log(self) -> list:
        """Get log of all actions performed.

        Returns:
            List of (action_type, timestamp) tuples
        """
        return self._action_log.copy()

    def clear_action_log(self) -> None:
        """Clear action log."""
        self._action_log.clear()

    def _wait_for_delay(self) -> None:
        """Wait for minimum action delay."""
        elapsed = time.time() - self._last_action_time
        if elapsed < self.action_delay:
            time.sleep(self.action_delay - elapsed)

    def __repr__(self) -> str:
        """Return string representation."""
        return f"DummyInputController(actions={len(self._action_log)}, holding={self._is_holding})"
