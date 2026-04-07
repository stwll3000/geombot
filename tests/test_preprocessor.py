"""Unit tests for FramePreprocessor and FrameStack."""

import pytest
import numpy as np
import cv2


class TestFramePreprocessor:
    """Test suite for FramePreprocessor."""

    def test_init(self):
        """Test FramePreprocessor initialization."""
        from src.capture.preprocessor import FramePreprocessor

        preprocessor = FramePreprocessor(
            target_width=84,
            target_height=84,
            grayscale=True,
            normalize=True,
        )

        assert preprocessor.target_width == 84
        assert preprocessor.target_height == 84
        assert preprocessor.grayscale is True
        assert preprocessor.normalize is True

    def test_to_grayscale(self):
        """Test BGR to grayscale conversion."""
        from src.capture.preprocessor import FramePreprocessor

        # Create BGR frame
        frame_bgr = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Convert to grayscale
        frame_gray = FramePreprocessor.to_grayscale(frame_bgr)

        assert frame_gray.shape == (100, 100)
        assert frame_gray.dtype == np.uint8

    def test_to_grayscale_already_gray(self):
        """Test grayscale conversion on already gray frame."""
        from src.capture.preprocessor import FramePreprocessor

        frame_gray = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        result = FramePreprocessor.to_grayscale(frame_gray)

        np.testing.assert_array_equal(result, frame_gray)

    @pytest.mark.parametrize(
        "input_size,target_size",
        [
            ((640, 480), (84, 84)),
            ((800, 600), (64, 64)),
            ((1920, 1080), (128, 128)),
        ],
    )
    def test_resize(self, input_size, target_size):
        """Test frame resizing with different dimensions."""
        from src.capture.preprocessor import FramePreprocessor

        w, h = input_size
        target_w, target_h = target_size

        frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        resized = FramePreprocessor.resize(frame, target_w, target_h)

        assert resized.shape == (target_h, target_w, 3)

    def test_normalize(self):
        """Test frame normalization."""
        from src.capture.preprocessor import FramePreprocessor

        frame = np.array([[0, 127, 255]], dtype=np.uint8)
        normalized = FramePreprocessor.normalize_frame(frame)

        assert normalized.dtype == np.float32
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0
        np.testing.assert_allclose(normalized, [[0.0, 127 / 255, 1.0]], rtol=1e-5)

    def test_crop_roi(self):
        """Test region of interest cropping."""
        from src.capture.preprocessor import FramePreprocessor

        frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        cropped = FramePreprocessor.crop_roi(frame, 100, 100, 500, 400)

        assert cropped.shape == (300, 400, 3)

    def test_crop_roi_boundary(self):
        """Test cropping with boundary coordinates."""
        from src.capture.preprocessor import FramePreprocessor

        frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Coordinates outside bounds should be clamped
        cropped = FramePreprocessor.crop_roi(frame, -10, -10, 150, 150)

        assert cropped.shape == (100, 100, 3)

    def test_preprocess_full_pipeline(self):
        """Test full preprocessing pipeline."""
        from src.capture.preprocessor import FramePreprocessor

        preprocessor = FramePreprocessor(
            target_width=84,
            target_height=84,
            grayscale=True,
            normalize=True,
            crop_region=(50, 50, 450, 350),
        )

        frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        processed = preprocessor.preprocess(frame)

        assert processed.shape == (84, 84)
        assert processed.dtype == np.float32
        assert processed.min() >= 0.0
        assert processed.max() <= 1.0

    def test_preprocess_no_grayscale(self):
        """Test preprocessing without grayscale conversion."""
        from src.capture.preprocessor import FramePreprocessor

        preprocessor = FramePreprocessor(
            target_width=84,
            target_height=84,
            grayscale=False,
            normalize=False,
        )

        frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        processed = preprocessor.preprocess(frame)

        assert processed.shape == (84, 84, 3)
        assert processed.dtype == np.uint8


class TestFrameStack:
    """Test suite for FrameStack."""

    def test_init(self):
        """Test FrameStack initialization."""
        from src.capture.preprocessor import FrameStack

        stack = FrameStack(n_frames=4)

        assert stack.n_frames == 4
        assert len(stack) == 0

    def test_reset(self):
        """Test resetting stack with initial frame."""
        from src.capture.preprocessor import FrameStack

        stack = FrameStack(n_frames=4)
        frame = np.random.rand(84, 84).astype(np.float32)

        stacked = stack.reset(frame)

        assert stacked.shape == (84, 84, 4)
        assert len(stack) == 4
        assert stack.is_full()

        # All frames should be identical after reset
        for i in range(4):
            np.testing.assert_array_equal(stacked[:, :, i], frame)

    def test_push(self):
        """Test pushing new frames to stack."""
        from src.capture.preprocessor import FrameStack

        stack = FrameStack(n_frames=4)

        # Create 5 different frames
        frames = [np.full((84, 84), i, dtype=np.float32) for i in range(5)]

        # Reset with first frame
        stack.reset(frames[0])

        # Push new frames
        for i in range(1, 5):
            stacked = stack.push(frames[i])

        # Check FIFO order: oldest frame should be frames[1], newest frames[4]
        assert stacked.shape == (84, 84, 4)
        np.testing.assert_array_equal(stacked[:, :, 0], frames[1])
        np.testing.assert_array_equal(stacked[:, :, 3], frames[4])

    def test_get(self):
        """Test getting current stack."""
        from src.capture.preprocessor import FrameStack

        stack = FrameStack(n_frames=3)
        frame = np.random.rand(84, 84).astype(np.float32)

        stack.reset(frame)
        stacked = stack.get()

        assert stacked.shape == (84, 84, 3)

    def test_get_empty_stack(self):
        """Test getting from empty stack raises error."""
        from src.capture.preprocessor import FrameStack

        stack = FrameStack(n_frames=4)

        with pytest.raises(RuntimeError, match="FrameStack is empty"):
            stack.get()

    def test_is_full(self):
        """Test checking if stack is full."""
        from src.capture.preprocessor import FrameStack

        stack = FrameStack(n_frames=3)
        frame = np.random.rand(84, 84).astype(np.float32)

        assert not stack.is_full()

        stack.reset(frame)
        assert stack.is_full()

    def test_clear(self):
        """Test clearing stack."""
        from src.capture.preprocessor import FrameStack

        stack = FrameStack(n_frames=4)
        frame = np.random.rand(84, 84).astype(np.float32)

        stack.reset(frame)
        assert len(stack) == 4

        stack.clear()
        assert len(stack) == 0
        assert not stack.is_full()

    def test_maxlen_behavior(self):
        """Test that deque maxlen works correctly."""
        from src.capture.preprocessor import FrameStack

        stack = FrameStack(n_frames=2)

        frames = [
            np.full((10, 10), 1.0, dtype=np.float32),
            np.full((10, 10), 2.0, dtype=np.float32),
            np.full((10, 10), 3.0, dtype=np.float32),
        ]

        stack.reset(frames[0])
        stack.push(frames[1])
        stacked = stack.push(frames[2])

        # Should only contain last 2 frames
        assert stacked.shape == (10, 10, 2)
        np.testing.assert_array_equal(stacked[:, :, 0], frames[1])
        np.testing.assert_array_equal(stacked[:, :, 1], frames[2])
