"""State detection for Geometry Dash game."""

import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, List
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim


logger = logging.getLogger(__name__)


class StateDetector:
    """Detects game state from screen frames."""

    def __init__(
        self,
        death_color_rgb: Tuple[int, int, int] = (255, 0, 0),
        player_color_rgb: Tuple[int, int, int] = (0, 255, 255),
        death_threshold: int = 50,
        ssim_threshold: float = 0.3,
    ) -> None:
        """Initialize StateDetector.

        Args:
            death_color_rgb: RGB color of death flash
            player_color_rgb: RGB color of player character
            death_threshold: Minimum consecutive pixels for death detection
            ssim_threshold: SSIM threshold for death detection (lower = more different)
        """
        self.death_color_bgr = tuple(reversed(death_color_rgb))
        self.player_color_bgr = tuple(reversed(player_color_rgb))
        self.death_threshold = death_threshold
        self.ssim_threshold = ssim_threshold

        self._templates: Dict[str, np.ndarray] = {}
        self._prev_frame: Optional[np.ndarray] = None

        logger.info(
            f"Initialized StateDetector: "
            f"death_color={death_color_rgb}, "
            f"player_color={player_color_rgb}"
        )

    def is_dead(self, frame: np.ndarray, method: str = "color") -> bool:
        """Detect if player is dead.

        Args:
            frame: Current frame in BGR format
            method: Detection method ('color' or 'ssim')

        Returns:
            True if player is dead, False otherwise
        """
        if method == "color":
            return self._is_dead_color(frame)
        elif method == "ssim":
            return self._is_dead_ssim(frame)
        else:
            raise ValueError(f"Unknown detection method: {method}")

    def _is_dead_color(self, frame: np.ndarray) -> bool:
        """Detect death by color flash.

        Args:
            frame: Current frame in BGR format

        Returns:
            True if death flash detected
        """
        # Convert death color to numpy array
        lower = np.array([max(0, c - 30) for c in self.death_color_bgr], dtype=np.uint8)
        upper = np.array(
            [min(255, c + 30) for c in self.death_color_bgr], dtype=np.uint8
        )

        # Create mask for death color
        mask = cv2.inRange(frame, lower, upper)

        # Count consecutive white pixels in mask
        max_consecutive = 0
        current_consecutive = 0

        # Check rows
        for row in mask:
            for pixel in row:
                if pixel > 0:
                    current_consecutive += 1
                    max_consecutive = max(max_consecutive, current_consecutive)
                else:
                    current_consecutive = 0

        is_dead = max_consecutive >= self.death_threshold

        if is_dead:
            logger.debug(
                f"Death detected by color: {max_consecutive} consecutive pixels"
            )

        return is_dead

    def _is_dead_ssim(self, frame: np.ndarray) -> bool:
        """Detect death by structural similarity change.

        Args:
            frame: Current frame in BGR format

        Returns:
            True if significant frame change detected
        """
        if self._prev_frame is None:
            self._prev_frame = frame.copy()
            return False

        # Convert to grayscale for SSIM
        gray_current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_prev = cv2.cvtColor(self._prev_frame, cv2.COLOR_BGR2GRAY)

        # Ensure same size
        if gray_current.shape != gray_prev.shape:
            gray_prev = cv2.resize(
                gray_prev, (gray_current.shape[1], gray_current.shape[0])
            )

        # Calculate SSIM
        similarity = ssim(gray_current, gray_prev)

        # Update previous frame
        self._prev_frame = frame.copy()

        is_dead = similarity < self.ssim_threshold

        if is_dead:
            logger.debug(f"Death detected by SSIM: {similarity:.3f}")

        return is_dead

    def get_player_mode(self, frame: np.ndarray) -> Optional[str]:
        """Detect current player mode.

        Args:
            frame: Current frame in BGR format

        Returns:
            Player mode name or None if not detected
        """
        if not self._templates:
            logger.warning("No templates loaded. Call load_templates() first.")
            return None

        best_match = None
        best_score = 0.0
        threshold = 0.6

        # Convert frame to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for mode_name, template in self._templates.items():
            # Template matching
            result = cv2.matchTemplate(gray_frame, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)

            if max_val > best_score:
                best_score = max_val
                best_match = mode_name

        if best_score >= threshold:
            logger.debug(
                f"Detected player mode: {best_match} (score: {best_score:.3f})"
            )
            return best_match

        return None

    def load_templates(self, template_dir: str) -> None:
        """Load player mode templates.

        Args:
            template_dir: Directory containing template images
        """
        template_path = Path(template_dir)

        if not template_path.exists():
            logger.warning(f"Template directory not found: {template_dir}")
            return

        modes = ["cube", "ship", "wave", "ball", "spider", "robot"]

        for mode in modes:
            template_file = template_path / f"{mode}.png"

            if template_file.exists():
                template = cv2.imread(str(template_file), cv2.IMREAD_GRAYSCALE)
                if template is not None:
                    self._templates[mode] = template
                    logger.info(f"Loaded template for {mode}: {template.shape}")
            else:
                logger.debug(f"Template not found: {template_file}")

        logger.info(f"Loaded {len(self._templates)} templates")

    def get_progress_percentage(self, frame: np.ndarray) -> float:
        """Detect progress percentage from progress bar.

        Args:
            frame: Current frame in BGR format

        Returns:
            Progress percentage (0-100)
        """
        # Progress bar is typically at the top of the screen
        # This is a simplified implementation - adjust based on actual game UI

        h, w = frame.shape[:2]
        progress_bar_region = frame[5:15, 50 : w - 50]  # Top region

        # Convert to grayscale
        gray = cv2.cvtColor(progress_bar_region, cv2.COLOR_BGR2GRAY)

        # Threshold to find bright pixels (progress bar)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

        # Calculate percentage of white pixels
        white_pixels = np.sum(binary > 0)
        total_pixels = binary.size

        progress = (white_pixels / total_pixels) * 100.0
        progress = min(100.0, max(0.0, progress))

        return progress

    def get_player_position(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """Find player position in frame.

        Args:
            frame: Current frame in BGR format

        Returns:
            (x, y) position of player center, or None if not found
        """
        # Create color range for player
        lower = np.array(
            [max(0, c - 40) for c in self.player_color_bgr], dtype=np.uint8
        )
        upper = np.array(
            [min(255, c + 40) for c in self.player_color_bgr], dtype=np.uint8
        )

        # Create mask
        mask = cv2.inRange(frame, lower, upper)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Find largest contour (likely the player)
        largest_contour = max(contours, key=cv2.contourArea)

        # Calculate centroid
        M = cv2.moments(largest_contour)

        if M["m00"] == 0:
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        return (cx, cy)

    def visualize(self, frame: np.ndarray) -> np.ndarray:
        """Draw detections on frame.

        Args:
            frame: Current frame in BGR format

        Returns:
            Frame with visualizations
        """
        vis_frame = frame.copy()

        # Detect player position
        player_pos = self.get_player_position(frame)
        if player_pos is not None:
            cv2.circle(vis_frame, player_pos, 10, (0, 255, 0), 2)
            cv2.putText(
                vis_frame,
                "Player",
                (player_pos[0] + 15, player_pos[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        # Detect mode
        mode = self.get_player_mode(frame)
        if mode is not None:
            cv2.putText(
                vis_frame,
                f"Mode: {mode}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        # Detect progress
        progress = self.get_progress_percentage(frame)
        cv2.putText(
            vis_frame,
            f"Progress: {progress:.1f}%",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Detect death
        is_dead = self.is_dead(frame, method="color")
        if is_dead:
            cv2.putText(
                vis_frame,
                "DEAD",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
            )

        return vis_frame

    def reset(self) -> None:
        """Reset detector state."""
        self._prev_frame = None
        logger.debug("StateDetector reset")
