"""Benchmark script for screen capture performance."""

import sys
import time
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.capture.screen import ScreenCapture


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run screen capture benchmark."""
    logger.info("Starting screen capture benchmark")

    # Test both backends
    backends = ["dxcam", "mss"]
    n_frames = 1000

    for backend_name in backends:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Testing {backend_name.upper()} backend")
        logger.info(f"{'=' * 60}")

        try:
            capture = ScreenCapture(backend=backend_name)

            # Run benchmark
            results = capture.benchmark(n_frames=n_frames)

            # Print results
            logger.info(f"\nBenchmark Results ({n_frames} frames):")
            logger.info(f"  Average time per frame: {results['avg_time_ms']:.2f} ms")
            logger.info(f"  Average FPS: {results['avg_fps']:.2f}")
            logger.info(f"  Min time: {results['min_time_ms']:.2f} ms")
            logger.info(f"  Max time: {results['max_time_ms']:.2f} ms")
            logger.info(f"  Success rate: {results['success_rate'] * 100:.1f}%")

        except Exception as e:
            logger.error(f"Failed to benchmark {backend_name}: {e}")
            continue

    logger.info(f"\n{'=' * 60}")
    logger.info("Benchmark complete")


if __name__ == "__main__":
    main()
