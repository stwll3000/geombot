"""Screen capture module with multiple backends."""

import logging
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Tuple, Dict, Any
import numpy as np

try:
    import dxcam

    DXCAM_AVAILABLE = True
except ImportError:
    DXCAM_AVAILABLE = False
    dxcam = None

try:
    import mss

    MSS_AVAILABLE = True
except ImportError:
    MSS_AVAILABLE = False
    mss = None


logger = logging.getLogger(__name__)


class CaptureBackend(ABC):
    """Abstract base class for screen capture backends."""

    @abstractmethod
    def grab(self) -> Optional[np.ndarray]:
        """Capture a frame.

        Returns:
            Frame as numpy array in BGR format, or None if capture failed
        """
        pass

    @abstractmethod
    def start(self) -> None:
        """Start capture session."""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stop capture session."""
        pass

    @abstractmethod
    def benchmark(self, n_frames: int = 300) -> Dict[str, float]:
        """Benchmark capture performance.

        Args:
            n_frames: Number of frames to capture for benchmark

        Returns:
            Dictionary with benchmark results
        """
        pass


class DXCamBackend(CaptureBackend):
    """DXCam backend for fast screen capture on Windows."""

    def __init__(self, region: Optional[Tuple[int, int, int, int]] = None) -> None:
        """Initialize DXCam backend.

        Args:
            region: Capture region as (x1, y1, x2, y2), or None for full screen

        Raises:
            RuntimeError: If DXCam is not available
        """
        if not DXCAM_AVAILABLE:
            raise RuntimeError(
                "DXCam is not available. Install with: pip install dxcam"
            )

        self.region = region
        self._camera = None
        self._fps_history: deque = deque(maxlen=60)
        self._last_time: Optional[float] = None

        logger.info(f"Initialized DXCamBackend with region: {region}")

    def start(self) -> None:
        """Start DXCam capture session."""
        try:
            self._camera = dxcam.create(region=self.region)
            self._camera.start(target_fps=60)
            self._last_time = time.perf_counter()
            logger.info("DXCam capture started")
        except Exception as e:
            logger.error(f"Failed to start DXCam: {e}")
            raise

    def stop(self) -> None:
        """Stop DXCam capture session."""
        if self._camera is not None:
            try:
                self._camera.stop()
                logger.info("DXCam capture stopped")
            except Exception as e:
                logger.warning(f"Error stopping DXCam: {e}")
            finally:
                self._camera = None

    def grab(self) -> Optional[np.ndarray]:
        """Capture a frame using DXCam.

        Returns:
            Frame as numpy array in BGR format, or None if capture failed
        """
        if self._camera is None:
            logger.warning("Camera not started. Call start() first.")
            return None

        try:
            frame = self._camera.get_latest_frame()

            if frame is None:
                return None

            # DXCam returns RGB, convert to BGR for OpenCV compatibility
            frame_bgr = frame[:, :, ::-1].copy()

            # Update FPS tracking
            current_time = time.perf_counter()
            if self._last_time is not None:
                fps = 1.0 / (current_time - self._last_time)
                self._fps_history.append(fps)
            self._last_time = current_time

            return frame_bgr
        except Exception as e:
            logger.error(f"Failed to capture frame: {e}")
            return None

    def get_fps(self) -> float:
        """Get current average FPS.

        Returns:
            Average FPS over last 60 frames
        """
        if not self._fps_history:
            return 0.0
        return sum(self._fps_history) / len(self._fps_history)

    def benchmark(self, n_frames: int = 300) -> Dict[str, float]:
        """Benchmark DXCam capture performance.

        Args:
            n_frames: Number of frames to capture

        Returns:
            Dictionary with benchmark results
        """
        logger.info(f"Starting DXCam benchmark with {n_frames} frames")

        was_running = self._camera is not None
        if not was_running:
            self.start()

        times = []
        successful_captures = 0

        for _ in range(n_frames):
            start = time.perf_counter()
            frame = self.grab()
            end = time.perf_counter()

            if frame is not None:
                times.append(end - start)
                successful_captures += 1

        if not was_running:
            self.stop()

        if not times:
            return {
                "avg_time_ms": 0.0,
                "avg_fps": 0.0,
                "min_time_ms": 0.0,
                "max_time_ms": 0.0,
                "success_rate": 0.0,
            }

        avg_time = np.mean(times)
        results = {
            "avg_time_ms": avg_time * 1000,
            "avg_fps": 1.0 / avg_time if avg_time > 0 else 0.0,
            "min_time_ms": np.min(times) * 1000,
            "max_time_ms": np.max(times) * 1000,
            "success_rate": successful_captures / n_frames,
        }

        logger.info(f"DXCam benchmark results: {results}")
        return results


class MSSBackend(CaptureBackend):
    """MSS backend for cross-platform screen capture."""

    def __init__(self, region: Optional[Tuple[int, int, int, int]] = None) -> None:
        """Initialize MSS backend.

        Args:
            region: Capture region as (x1, y1, x2, y2), or None for full screen

        Raises:
            RuntimeError: If MSS is not available
        """
        if not MSS_AVAILABLE:
            raise RuntimeError("MSS is not available. Install with: pip install mss")

        self.region = region
        self._sct = None
        self._monitor = None
        self._fps_history: deque = deque(maxlen=60)
        self._last_time: Optional[float] = None

        logger.info(f"Initialized MSSBackend with region: {region}")

    def start(self) -> None:
        """Start MSS capture session."""
        try:
            self._sct = mss.mss()

            if self.region is not None:
                x1, y1, x2, y2 = self.region
                self._monitor = {
                    "left": x1,
                    "top": y1,
                    "width": x2 - x1,
                    "height": y2 - y1,
                }
            else:
                self._monitor = self._sct.monitors[1]  # Primary monitor

            self._last_time = time.perf_counter()
            logger.info("MSS capture started")
        except Exception as e:
            logger.error(f"Failed to start MSS: {e}")
            raise

    def stop(self) -> None:
        """Stop MSS capture session."""
        if self._sct is not None:
            try:
                self._sct.close()
                logger.info("MSS capture stopped")
            except Exception as e:
                logger.warning(f"Error stopping MSS: {e}")
            finally:
                self._sct = None

    def grab(self) -> Optional[np.ndarray]:
        """Capture a frame using MSS.

        Returns:
            Frame as numpy array in BGR format, or None if capture failed
        """
        if self._sct is None or self._monitor is None:
            logger.warning("MSS not started. Call start() first.")
            return None

        try:
            screenshot = self._sct.grab(self._monitor)

            # Convert to numpy array (BGRA format)
            frame = np.array(screenshot)

            # Convert BGRA to BGR
            frame_bgr = frame[:, :, :3]

            # Update FPS tracking
            current_time = time.perf_counter()
            if self._last_time is not None:
                fps = 1.0 / (current_time - self._last_time)
                self._fps_history.append(fps)
            self._last_time = current_time

            return frame_bgr
        except Exception as e:
            logger.error(f"Failed to capture frame: {e}")
            return None

    def get_fps(self) -> float:
        """Get current average FPS.

        Returns:
            Average FPS over last 60 frames
        """
        if not self._fps_history:
            return 0.0
        return sum(self._fps_history) / len(self._fps_history)

    def benchmark(self, n_frames: int = 300) -> Dict[str, float]:
        """Benchmark MSS capture performance.

        Args:
            n_frames: Number of frames to capture

        Returns:
            Dictionary with benchmark results
        """
        logger.info(f"Starting MSS benchmark with {n_frames} frames")

        was_running = self._sct is not None
        if not was_running:
            self.start()

        times = []
        successful_captures = 0

        for _ in range(n_frames):
            start = time.perf_counter()
            frame = self.grab()
            end = time.perf_counter()

            if frame is not None:
                times.append(end - start)
                successful_captures += 1

        if not was_running:
            self.stop()

        if not times:
            return {
                "avg_time_ms": 0.0,
                "avg_fps": 0.0,
                "min_time_ms": 0.0,
                "max_time_ms": 0.0,
                "success_rate": 0.0,
            }

        avg_time = np.mean(times)
        results = {
            "avg_time_ms": avg_time * 1000,
            "avg_fps": 1.0 / avg_time if avg_time > 0 else 0.0,
            "min_time_ms": np.min(times) * 1000,
            "max_time_ms": np.max(times) * 1000,
            "success_rate": successful_captures / n_frames,
        }

        logger.info(f"MSS benchmark results: {results}")
        return results


class ScreenCapture:
    """Facade for screen capture with automatic backend selection."""

    def __init__(
        self, backend: str = "dxcam", region: Optional[Tuple[int, int, int, int]] = None
    ) -> None:
        """Initialize ScreenCapture.

        Args:
            backend: Backend to use ('dxcam' or 'mss')
            region: Capture region as (x1, y1, x2, y2), or None for full screen
        """
        self.region = region
        self._backend: Optional[CaptureBackend] = None

        # Try to initialize requested backend
        if backend == "dxcam":
            if DXCAM_AVAILABLE:
                try:
                    self._backend = DXCamBackend(region)
                    logger.info("Using DXCam backend")
                except Exception as e:
                    logger.warning(f"Failed to initialize DXCam: {e}")
            else:
                logger.warning("DXCam not available, falling back to MSS")

        # Fallback to MSS
        if self._backend is None:
            if MSS_AVAILABLE:
                self._backend = MSSBackend(region)
                logger.info("Using MSS backend")
            else:
                raise RuntimeError(
                    "No capture backend available. Install dxcam or mss."
                )

    def start(self) -> None:
        """Start capture session."""
        if self._backend is not None:
            self._backend.start()

    def stop(self) -> None:
        """Stop capture session."""
        if self._backend is not None:
            self._backend.stop()

    def grab(self) -> Optional[np.ndarray]:
        """Capture a frame.

        Returns:
            Frame as numpy array in BGR format, or None if capture failed
        """
        if self._backend is None:
            return None
        return self._backend.grab()

    def get_fps(self) -> float:
        """Get current average FPS.

        Returns:
            Average FPS
        """
        if self._backend is None:
            return 0.0
        return self._backend.get_fps()

    def benchmark(self, n_frames: int = 300) -> Dict[str, float]:
        """Benchmark capture performance.

        Args:
            n_frames: Number of frames to capture

        Returns:
            Dictionary with benchmark results
        """
        if self._backend is None:
            return {}
        return self._backend.benchmark(n_frames)

    def __enter__(self) -> "ScreenCapture":
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.stop()

    def __repr__(self) -> str:
        """Return string representation."""
        backend_name = self._backend.__class__.__name__ if self._backend else "None"
        return f"ScreenCapture(backend={backend_name}, region={self.region})"
