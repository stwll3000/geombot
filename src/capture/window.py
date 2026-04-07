"""Window management for Geometry Dash game."""

import logging
import sys
from typing import Optional, Tuple

if sys.platform == "win32":
    import win32gui
    import win32process
    import win32con
else:
    win32gui = None
    win32process = None
    win32con = None


logger = logging.getLogger(__name__)


class WindowNotFoundError(Exception):
    """Raised when game window cannot be found."""

    pass


class GameWindow:
    """Manages interaction with Geometry Dash game window."""

    def __init__(self, title: str = "Geometry Dash") -> None:
        """Initialize GameWindow.

        Args:
            title: Window title to search for

        Raises:
            RuntimeError: If running on non-Windows platform without win32gui
        """
        if sys.platform != "win32" or win32gui is None:
            raise RuntimeError("GameWindow requires Windows platform with pywin32")

        self.title = title
        self._hwnd: Optional[int] = None
        self._pid: Optional[int] = None

        logger.info(f"Initialized GameWindow for title: {title}")

    def find_window(self, title: Optional[str] = None) -> int:
        """Find game window by title.

        Args:
            title: Window title to search for. If None, uses self.title

        Returns:
            Window handle (HWND)

        Raises:
            WindowNotFoundError: If window is not found
        """
        search_title = title or self.title

        logger.debug(f"Searching for window with title: {search_title}")

        hwnd = win32gui.FindWindow(None, search_title)

        if hwnd == 0:
            # Try partial match
            hwnd = self._find_window_partial(search_title)

        if hwnd == 0:
            error_msg = f"Window not found: {search_title}"
            logger.error(error_msg)
            raise WindowNotFoundError(error_msg)

        self._hwnd = hwnd

        # Get process ID
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        self._pid = pid

        logger.info(f"Found window: HWND={hwnd}, PID={pid}")

        return hwnd

    def _find_window_partial(self, title: str) -> int:
        """Find window by partial title match.

        Args:
            title: Partial window title to search for

        Returns:
            Window handle (HWND) or 0 if not found
        """
        result = {"hwnd": 0}

        def callback(hwnd: int, extra: dict) -> bool:
            if win32gui.IsWindowVisible(hwnd):
                window_title = win32gui.GetWindowText(hwnd)
                if title.lower() in window_title.lower():
                    extra["hwnd"] = hwnd
                    return False  # Stop enumeration
            return True  # Continue enumeration

        win32gui.EnumWindows(callback, result)

        return result["hwnd"]

    def get_window_rect(self) -> Tuple[int, int, int, int]:
        """Get window coordinates.

        Returns:
            Tuple of (x1, y1, x2, y2) coordinates

        Raises:
            WindowNotFoundError: If window handle is not set
        """
        if self._hwnd is None:
            raise WindowNotFoundError(
                "Window handle not set. Call find_window() first."
            )

        try:
            rect = win32gui.GetWindowRect(self._hwnd)
            logger.debug(f"Window rect: {rect}")
            return rect
        except Exception as e:
            logger.error(f"Failed to get window rect: {e}")
            raise

    def get_client_rect(self) -> Tuple[int, int, int, int]:
        """Get client area coordinates (excluding title bar and borders).

        Returns:
            Tuple of (x1, y1, x2, y2) coordinates in screen space

        Raises:
            WindowNotFoundError: If window handle is not set
        """
        if self._hwnd is None:
            raise WindowNotFoundError(
                "Window handle not set. Call find_window() first."
            )

        try:
            # Get client rect (relative to window)
            left, top, right, bottom = win32gui.GetClientRect(self._hwnd)

            # Convert to screen coordinates
            screen_left, screen_top = win32gui.ClientToScreen(self._hwnd, (left, top))
            screen_right, screen_bottom = win32gui.ClientToScreen(
                self._hwnd, (right, bottom)
            )

            rect = (screen_left, screen_top, screen_right, screen_bottom)
            logger.debug(f"Client rect: {rect}")
            return rect
        except Exception as e:
            logger.error(f"Failed to get client rect: {e}")
            raise

    def focus_window(self) -> None:
        """Bring window to foreground.

        Raises:
            WindowNotFoundError: If window handle is not set
        """
        if self._hwnd is None:
            raise WindowNotFoundError(
                "Window handle not set. Call find_window() first."
            )

        try:
            # Restore if minimized
            if win32gui.IsIconic(self._hwnd):
                win32gui.ShowWindow(self._hwnd, win32con.SW_RESTORE)

            # Bring to foreground
            win32gui.SetForegroundWindow(self._hwnd)
            logger.info("Window brought to foreground")
        except Exception as e:
            logger.error(f"Failed to focus window: {e}")
            raise

    def is_window_alive(self) -> bool:
        """Check if window still exists.

        Returns:
            True if window exists, False otherwise
        """
        if self._hwnd is None:
            return False

        try:
            return win32gui.IsWindow(self._hwnd)
        except Exception as e:
            logger.warning(f"Error checking window status: {e}")
            return False

    def get_process_handle(self) -> int:
        """Get process ID of the game.

        Returns:
            Process ID (PID)

        Raises:
            WindowNotFoundError: If window handle is not set
        """
        if self._hwnd is None:
            raise WindowNotFoundError(
                "Window handle not set. Call find_window() first."
            )

        if self._pid is None:
            _, pid = win32process.GetWindowThreadProcessId(self._hwnd)
            self._pid = pid

        logger.debug(f"Process ID: {self._pid}")
        return self._pid

    @property
    def hwnd(self) -> Optional[int]:
        """Get window handle.

        Returns:
            Window handle (HWND) or None if not set
        """
        return self._hwnd

    @property
    def pid(self) -> Optional[int]:
        """Get process ID.

        Returns:
            Process ID (PID) or None if not set
        """
        return self._pid

    def __repr__(self) -> str:
        """Return string representation."""
        return f"GameWindow(title='{self.title}', hwnd={self._hwnd}, pid={self._pid})"
