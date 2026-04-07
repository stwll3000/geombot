"""Interactive script to test state detector in real-time."""

import sys
import time
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
from src.capture.screen import ScreenCapture
from src.capture.state_detector import StateDetector


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run interactive state detector test."""
    logger.info("Starting state detector test")
    logger.info("Press 'q' to quit, 's' to toggle SSIM detection")

    # Initialize components
    capture = ScreenCapture(backend="dxcam")
    detector = StateDetector(
        death_color_rgb=(255, 0, 0),
        player_color_rgb=(0, 255, 255),
    )

    # Try to load templates
    template_dir = Path(__file__).parent.parent / "src" / "capture" / "templates"
    if template_dir.exists():
        detector.load_templates(str(template_dir))
    else:
        logger.warning(f"Template directory not found: {template_dir}")

    use_ssim = False

    try:
        with capture:
            logger.info("Capture started. Showing detections...")

            while True:
                # Capture frame
                frame = capture.grab()

                if frame is None:
                    logger.warning("Failed to capture frame")
                    time.sleep(0.1)
                    continue

                # Visualize detections
                vis_frame = detector.visualize(frame)

                # Add detection method indicator
                method_text = f"Detection: {'SSIM' if use_ssim else 'Color'}"
                cv2.putText(
                    vis_frame,
                    method_text,
                    (10, vis_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                # Add FPS
                fps = capture.get_fps()
                cv2.putText(
                    vis_frame,
                    f"FPS: {fps:.1f}",
                    (vis_frame.shape[1] - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                # Show frame
                cv2.imshow("State Detector Test", vis_frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    logger.info("Quit requested")
                    break
                elif key == ord("s"):
                    use_ssim = not use_ssim
                    logger.info(
                        f"Switched to {'SSIM' if use_ssim else 'Color'} detection"
                    )
                    detector.reset()

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error during test: {e}", exc_info=True)
    finally:
        cv2.destroyAllWindows()
        logger.info("Test completed")


if __name__ == "__main__":
    main()
