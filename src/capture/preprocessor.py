"""Frame preprocessing and stacking for RL observations."""

import logging
from collections import deque
from typing import Optional, Tuple
import numpy as np
import cv2


logger = logging.getLogger(__name__)


class FramePreprocessor:
    """Preprocesses raw game frames for RL agent."""

    def __init__(
        self,
        target_width: int = 84,
        target_height: int = 84,
        grayscale: bool = True,
        normalize: bool = True,
        crop_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Initialize FramePreprocessor.

        Args:
            target_width: Target width after resize
            target_height: Target height after resize
            grayscale: Whether to convert to grayscale
            normalize: Whether to normalize to [0, 1]
            crop_region: Optional crop region as (x1, y1, x2, y2)
        """
        self.target_width = target_width
        self.target_height = target_height
        self.grayscale = grayscale
        self.normalize = normalize
        self.crop_region = crop_region

        logger.info(
            f"Initialized FramePreprocessor: "
            f"size=({target_width}x{target_height}), "
            f"grayscale={grayscale}, normalize={normalize}, "
            f"crop_region={crop_region}"
        )

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Apply full preprocessing pipeline to frame.

        Args:
            frame: Input frame in BGR format

        Returns:
            Preprocessed frame
        """
        # Crop region of interest
        if self.crop_region is not None:
            frame = self.crop_roi(frame, *self.crop_region)

        # Convert to grayscale
        if self.grayscale:
            frame = self.to_grayscale(frame)

        # Resize
        frame = self.resize(frame, self.target_width, self.target_height)

        # Normalize
        if self.normalize:
            frame = self.normalize_frame(frame)

        return frame

    @staticmethod
    def to_grayscale(frame: np.ndarray) -> np.ndarray:
        """Convert BGR frame to grayscale.

        Args:
            frame: Input frame in BGR format

        Returns:
            Grayscale frame as 2D array
        """
        if len(frame.shape) == 2:
            # Already grayscale
            return frame

        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
        """Resize frame to target dimensions.

        Args:
            frame: Input frame
            width: Target width
            height: Target height

        Returns:
            Resized frame
        """
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def normalize_frame(frame: np.ndarray) -> np.ndarray:
        """Normalize frame to [0, 1] range.

        Args:
            frame: Input frame (uint8)

        Returns:
            Normalized frame (float32)
        """
        return frame.astype(np.float32) / 255.0

    @staticmethod
    def crop_roi(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """Crop region of interest from frame.

        Args:
            frame: Input frame
            x1: Left coordinate
            y1: Top coordinate
            x2: Right coordinate
            y2: Bottom coordinate

        Returns:
            Cropped frame
        """
        # Ensure coordinates are within bounds
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h))
        y2 = max(0, min(y2, h))

        return frame[y1:y2, x1:x2]


class FrameStack:
    """Stacks multiple frames for temporal information."""

    def __init__(self, n_frames: int = 4) -> None:
        """Initialize FrameStack.

        Args:
            n_frames: Number of frames to stack
        """
        self.n_frames = n_frames
        self._frames: deque = deque(maxlen=n_frames)

        logger.info(f"Initialized FrameStack with {n_frames} frames")

    def reset(self, initial_frame: np.ndarray) -> np.ndarray:
        """Reset stack with initial frame.

        Args:
            initial_frame: First frame to fill the stack

        Returns:
            Stacked frames as (H, W, N) array
        """
        self._frames.clear()

        # Fill deque with copies of initial frame
        for _ in range(self.n_frames):
            self._frames.append(initial_frame.copy())

        return self.get()

    def push(self, frame: np.ndarray) -> np.ndarray:
        """Add new frame to stack.

        Args:
            frame: New frame to add

        Returns:
            Stacked frames as (H, W, N) array
        """
        self._frames.append(frame)
        return self.get()

    def get(self) -> np.ndarray:
        """Get current frame stack.

        Returns:
            Stacked frames as (H, W, N) array
        """
        if len(self._frames) == 0:
            raise RuntimeError("FrameStack is empty. Call reset() first.")

        # Stack along last axis: (H, W, N)
        stacked = np.stack(list(self._frames), axis=-1)
        return stacked

    def is_full(self) -> bool:
        """Check if stack is full.

        Returns:
            True if stack contains n_frames
        """
        return len(self._frames) == self.n_frames

    def clear(self) -> None:
        """Clear all frames from stack."""
        self._frames.clear()

    def __len__(self) -> int:
        """Get number of frames in stack."""
        return len(self._frames)

    def __repr__(self) -> str:
        """Return string representation."""
        return f"FrameStack(n_frames={self.n_frames}, current_size={len(self._frames)})"
