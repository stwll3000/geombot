"""Unit tests for ScreenCapture module."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock


@pytest.fixture
def mock_dxcam():
    """Mock dxcam module."""
    with patch("src.capture.screen.dxcam") as mock:
        with patch("src.capture.screen.DXCAM_AVAILABLE", True):
            yield mock


@pytest.fixture
def mock_mss():
    """Mock mss module."""
    with patch("src.capture.screen.mss") as mock:
        with patch("src.capture.screen.MSS_AVAILABLE", True):
            yield mock


class TestDXCamBackend:
    """Test suite for DXCamBackend."""

    def test_init(self, mock_dxcam):
        """Test DXCamBackend initialization."""
        from src.capture.screen import DXCamBackend

        backend = DXCamBackend(region=(0, 0, 800, 600))
        assert backend.region == (0, 0, 800, 600)
        assert backend._camera is None

    def test_start(self, mock_dxcam):
        """Test starting capture."""
        from src.capture.screen import DXCamBackend

        mock_camera = Mock()
        mock_dxcam.create.return_value = mock_camera

        backend = DXCamBackend()
        backend.start()

        mock_dxcam.create.assert_called_once()
        mock_camera.start.assert_called_once_with(target_fps=60)
        assert backend._camera is not None

    def test_stop(self, mock_dxcam):
        """Test stopping capture."""
        from src.capture.screen import DXCamBackend

        mock_camera = Mock()
        mock_dxcam.create.return_value = mock_camera

        backend = DXCamBackend()
        backend.start()
        backend.stop()

        mock_camera.stop.assert_called_once()
        assert backend._camera is None

    def test_grab_success(self, mock_dxcam):
        """Test successful frame capture."""
        from src.capture.screen import DXCamBackend

        # Create mock RGB frame
        mock_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        mock_camera = Mock()
        mock_camera.get_latest_frame.return_value = mock_frame
        mock_dxcam.create.return_value = mock_camera

        backend = DXCamBackend()
        backend.start()
        frame = backend.grab()

        assert frame is not None
        assert frame.shape == (600, 800, 3)
        # Check BGR conversion (should be reversed)
        np.testing.assert_array_equal(frame, mock_frame[:, :, ::-1])

    def test_grab_without_start(self, mock_dxcam):
        """Test grabbing without starting."""
        from src.capture.screen import DXCamBackend

        backend = DXCamBackend()
        frame = backend.grab()

        assert frame is None

    def test_benchmark(self, mock_dxcam):
        """Test benchmark functionality."""
        from src.capture.screen import DXCamBackend

        mock_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        mock_camera = Mock()
        mock_camera.get_latest_frame.return_value = mock_frame
        mock_dxcam.create.return_value = mock_camera

        backend = DXCamBackend()
        results = backend.benchmark(n_frames=10)

        assert "avg_time_ms" in results
        assert "avg_fps" in results
        assert "success_rate" in results
        assert results["success_rate"] > 0


class TestMSSBackend:
    """Test suite for MSSBackend."""

    def test_init(self, mock_mss):
        """Test MSSBackend initialization."""
        from src.capture.screen import MSSBackend

        backend = MSSBackend(region=(0, 0, 800, 600))
        assert backend.region == (0, 0, 800, 600)
        assert backend._sct is None

    def test_start(self, mock_mss):
        """Test starting capture."""
        from src.capture.screen import MSSBackend

        mock_sct_instance = Mock()
        mock_mss.mss.return_value = mock_sct_instance

        backend = MSSBackend(region=(100, 100, 900, 700))
        backend.start()

        mock_mss.mss.assert_called_once()
        assert backend._sct is not None
        assert backend._monitor == {
            "left": 100,
            "top": 100,
            "width": 800,
            "height": 600,
        }

    def test_stop(self, mock_mss):
        """Test stopping capture."""
        from src.capture.screen import MSSBackend

        mock_sct_instance = Mock()
        mock_mss.mss.return_value = mock_sct_instance

        backend = MSSBackend()
        backend.start()
        backend.stop()

        mock_sct_instance.close.assert_called_once()
        assert backend._sct is None

    def test_grab_success(self, mock_mss):
        """Test successful frame capture."""
        from src.capture.screen import MSSBackend

        # Create mock BGRA frame
        mock_screenshot = Mock()
        mock_screenshot.__array__ = lambda: np.random.randint(
            0, 255, (600, 800, 4), dtype=np.uint8
        )

        mock_sct_instance = Mock()
        mock_sct_instance.grab.return_value = mock_screenshot
        mock_sct_instance.monitors = [
            None,
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]
        mock_mss.mss.return_value = mock_sct_instance

        backend = MSSBackend()
        backend.start()
        frame = backend.grab()

        assert frame is not None
        assert frame.shape == (600, 800, 3)  # BGR without alpha

    def test_grab_without_start(self, mock_mss):
        """Test grabbing without starting."""
        from src.capture.screen import MSSBackend

        backend = MSSBackend()
        frame = backend.grab()

        assert frame is None


class TestScreenCapture:
    """Test suite for ScreenCapture facade."""

    def test_init_dxcam(self, mock_dxcam):
        """Test initialization with DXCam backend."""
        from src.capture.screen import ScreenCapture

        mock_camera = Mock()
        mock_dxcam.create.return_value = mock_camera

        capture = ScreenCapture(backend="dxcam", region=(0, 0, 800, 600))

        assert capture._backend is not None
        assert capture.region == (0, 0, 800, 600)

    def test_init_mss_fallback(self, mock_mss):
        """Test fallback to MSS when DXCam unavailable."""
        from src.capture.screen import ScreenCapture

        with patch("src.capture.screen.DXCAM_AVAILABLE", False):
            mock_sct = Mock()
            mock_mss.mss.return_value = mock_sct

            capture = ScreenCapture(backend="dxcam")

            assert capture._backend is not None

    def test_context_manager(self, mock_dxcam):
        """Test context manager usage."""
        from src.capture.screen import ScreenCapture

        mock_camera = Mock()
        mock_dxcam.create.return_value = mock_camera

        with ScreenCapture(backend="dxcam") as capture:
            assert capture._backend is not None

        mock_camera.stop.assert_called_once()

    def test_grab(self, mock_dxcam):
        """Test frame grabbing."""
        from src.capture.screen import ScreenCapture

        mock_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        mock_camera = Mock()
        mock_camera.get_latest_frame.return_value = mock_frame
        mock_dxcam.create.return_value = mock_camera

        capture = ScreenCapture(backend="dxcam")
        capture.start()
        frame = capture.grab()

        assert frame is not None
        assert isinstance(frame, np.ndarray)
