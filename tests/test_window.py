"""Unit tests for GameWindow class."""

import pytest
import sys
from unittest.mock import Mock, patch, MagicMock

# Skip tests if not on Windows
pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="GameWindow tests require Windows platform"
)


@pytest.fixture
def mock_win32gui():
    """Mock win32gui module."""
    with patch("src.capture.window.win32gui") as mock:
        yield mock


@pytest.fixture
def mock_win32process():
    """Mock win32process module."""
    with patch("src.capture.window.win32process") as mock:
        yield mock


@pytest.fixture
def mock_win32con():
    """Mock win32con module."""
    with patch("src.capture.window.win32con") as mock:
        yield mock


class TestGameWindow:
    """Test suite for GameWindow class."""

    def test_init(self):
        """Test GameWindow initialization."""
        from src.capture.window import GameWindow

        window = GameWindow("Test Window")
        assert window.title == "Test Window"
        assert window.hwnd is None
        assert window.pid is None

    def test_find_window_success(self, mock_win32gui, mock_win32process):
        """Test successful window finding."""
        from src.capture.window import GameWindow

        # Mock FindWindow to return valid HWND
        mock_win32gui.FindWindow.return_value = 12345
        mock_win32process.GetWindowThreadProcessId.return_value = (1, 9999)

        window = GameWindow("Geometry Dash")
        hwnd = window.find_window()

        assert hwnd == 12345
        assert window.hwnd == 12345
        assert window.pid == 9999
        mock_win32gui.FindWindow.assert_called_once_with(None, "Geometry Dash")

    def test_find_window_not_found(self, mock_win32gui):
        """Test window not found raises exception."""
        from src.capture.window import GameWindow, WindowNotFoundError

        # Mock FindWindow to return 0 (not found)
        mock_win32gui.FindWindow.return_value = 0
        mock_win32gui.EnumWindows.return_value = None

        window = GameWindow("Nonexistent Window")

        with pytest.raises(WindowNotFoundError):
            window.find_window()

    def test_get_window_rect(self, mock_win32gui, mock_win32process):
        """Test getting window rectangle."""
        from src.capture.window import GameWindow

        mock_win32gui.FindWindow.return_value = 12345
        mock_win32process.GetWindowThreadProcessId.return_value = (1, 9999)
        mock_win32gui.GetWindowRect.return_value = (100, 100, 900, 700)

        window = GameWindow()
        window.find_window()
        rect = window.get_window_rect()

        assert rect == (100, 100, 900, 700)
        mock_win32gui.GetWindowRect.assert_called_once_with(12345)

    def test_get_window_rect_without_hwnd(self):
        """Test getting window rect without finding window first."""
        from src.capture.window import GameWindow, WindowNotFoundError

        window = GameWindow()

        with pytest.raises(WindowNotFoundError):
            window.get_window_rect()

    def test_get_client_rect(self, mock_win32gui, mock_win32process):
        """Test getting client area rectangle."""
        from src.capture.window import GameWindow

        mock_win32gui.FindWindow.return_value = 12345
        mock_win32process.GetWindowThreadProcessId.return_value = (1, 9999)
        mock_win32gui.GetClientRect.return_value = (0, 0, 800, 600)
        mock_win32gui.ClientToScreen.side_effect = [(110, 130), (910, 730)]

        window = GameWindow()
        window.find_window()
        rect = window.get_client_rect()

        assert rect == (110, 130, 910, 730)

    def test_focus_window(self, mock_win32gui, mock_win32process, mock_win32con):
        """Test focusing window."""
        from src.capture.window import GameWindow

        mock_win32gui.FindWindow.return_value = 12345
        mock_win32process.GetWindowThreadProcessId.return_value = (1, 9999)
        mock_win32gui.IsIconic.return_value = False

        window = GameWindow()
        window.find_window()
        window.focus_window()

        mock_win32gui.SetForegroundWindow.assert_called_once_with(12345)

    def test_focus_window_minimized(
        self, mock_win32gui, mock_win32process, mock_win32con
    ):
        """Test focusing minimized window."""
        from src.capture.window import GameWindow

        mock_win32gui.FindWindow.return_value = 12345
        mock_win32process.GetWindowThreadProcessId.return_value = (1, 9999)
        mock_win32gui.IsIconic.return_value = True
        mock_win32con.SW_RESTORE = 9

        window = GameWindow()
        window.find_window()
        window.focus_window()

        mock_win32gui.ShowWindow.assert_called_once_with(12345, 9)
        mock_win32gui.SetForegroundWindow.assert_called_once_with(12345)

    def test_is_window_alive(self, mock_win32gui, mock_win32process):
        """Test checking if window is alive."""
        from src.capture.window import GameWindow

        mock_win32gui.FindWindow.return_value = 12345
        mock_win32process.GetWindowThreadProcessId.return_value = (1, 9999)
        mock_win32gui.IsWindow.return_value = True

        window = GameWindow()
        window.find_window()

        assert window.is_window_alive() is True
        mock_win32gui.IsWindow.assert_called_once_with(12345)

    def test_is_window_alive_no_hwnd(self):
        """Test checking if window is alive without HWND."""
        from src.capture.window import GameWindow

        window = GameWindow()
        assert window.is_window_alive() is False

    def test_get_process_handle(self, mock_win32gui, mock_win32process):
        """Test getting process handle."""
        from src.capture.window import GameWindow

        mock_win32gui.FindWindow.return_value = 12345
        mock_win32process.GetWindowThreadProcessId.return_value = (1, 9999)

        window = GameWindow()
        window.find_window()
        pid = window.get_process_handle()

        assert pid == 9999
