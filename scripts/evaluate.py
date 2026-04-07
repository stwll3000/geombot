"""Evaluation script for trained Geometry Dash agent."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.ppo_agent import GDAgent
from src.config.loader import Config
from src.env.gd_env import GeometryDashEnv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("logs/evaluation.log")],
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Evaluate trained PPO agent for Geometry Dash"
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to saved model (without .zip extension)",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="src/config/config.yaml",
        help="Path to config.yaml file",
    )

    parser.add_argument(
        "--episodes", type=int, default=20, help="Number of episodes to evaluate"
    )

    parser.add_argument(
        "--render",
        action="store_true",
        help="Show window with overlay during evaluation",
    )

    parser.add_argument(
        "--record", action="store_true", help="Record video of evaluation"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="logs/eval_results.json",
        help="Path to save evaluation results",
    )

    parser.add_argument(
        "--video-path",
        type=str,
        default="logs/eval_video.mp4",
        help="Path to save recorded video",
    )

    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic policy",
    )

    return parser.parse_args()


class VideoRecorder:
    """Video recorder with overlay."""

    def __init__(self, output_path: str, fps: int = 30, frame_size: tuple = (800, 600)):
        """
        Initialize video recorder.

        Args:
            output_path: Path to save video
            fps: Frames per second
            frame_size: Frame size (width, height)
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.output_path), fourcc, fps, frame_size)

        logger.info(f"Initialized video recorder: {output_path}")

    def add_frame(
        self, frame: np.ndarray, info: dict, reward: float, action: int
    ) -> None:
        """
        Add frame with overlay to video.

        Args:
            frame: Frame to add
            info: Info dictionary from environment
            reward: Current reward
            action: Current action
        """
        # Create overlay
        overlay_frame = frame.copy()

        # Add text with shadow for readability
        text_lines = [
            f"Progress: {info.get('progress', 0.0):.1f}%",
            f"Reward: {reward:+.2f}",
            f"Action: {'JUMP' if action == 1 else 'NONE'}",
            f"Mode: {info.get('player_mode', 'UNKNOWN').upper()}",
            f"Steps: {info.get('steps', 0)}",
        ]

        y_offset = 30
        for line in text_lines:
            # Shadow
            cv2.putText(
                overlay_frame,
                line,
                (12, y_offset + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            # Text
            cv2.putText(
                overlay_frame,
                line,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            y_offset += 30

        self.writer.write(overlay_frame)

    def close(self) -> None:
        """Close video writer."""
        self.writer.release()
        logger.info(f"Video saved to {self.output_path}")


def render_frame(
    frame: np.ndarray,
    info: dict,
    reward: float,
    action: int,
    episode: int,
    total_episodes: int,
) -> np.ndarray:
    """
    Render frame with overlay for display.

    Args:
        frame: Frame to render
        info: Info dictionary
        reward: Current reward
        action: Current action
        episode: Current episode number
        total_episodes: Total number of episodes

    Returns:
        Frame with overlay
    """
    display_frame = frame.copy()

    # Add text overlay
    text_lines = [
        f"Episode: {episode}/{total_episodes}",
        f"Progress: {info.get('progress', 0.0):.1f}%",
        f"Reward: {reward:+.2f}",
        f"Action: {'JUMP' if action == 1 else 'NONE'}",
        f"Mode: {info.get('player_mode', 'UNKNOWN').upper()}",
        f"Steps: {info.get('steps', 0)}",
        f"FPS: {info.get('fps', 0.0):.1f}",
    ]

    y_offset = 30
    for line in text_lines:
        # Shadow
        cv2.putText(
            display_frame,
            line,
            (12, y_offset + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        # Text
        cv2.putText(
            display_frame,
            line,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
        y_offset += 30

    return display_frame


def evaluate_episode(
    agent: GDAgent,
    env: GeometryDashEnv,
    episode: int,
    total_episodes: int,
    deterministic: bool,
    render: bool,
    recorder: Optional[VideoRecorder],
) -> dict:
    """
    Evaluate single episode.

    Args:
        agent: Agent to evaluate
        env: Environment
        episode: Episode number
        total_episodes: Total episodes
        deterministic: Use deterministic policy
        render: Show rendering
        recorder: Video recorder (optional)

    Returns:
        Episode statistics
    """
    obs, info = env.reset()
    done = False
    episode_reward = 0.0
    max_progress = 0.0
    steps = 0
    died_at = None

    logger.info(f"Starting episode {episode}/{total_episodes}")

    while not done:
        # Predict action
        action = agent.predict(obs, deterministic=deterministic)

        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        episode_reward += reward
        max_progress = max(max_progress, info.get("progress", 0.0))
        steps += 1

        # Record death position
        if terminated and died_at is None:
            died_at = info.get("progress", 0.0)

        # Render if requested
        if render or recorder:
            frame = env.render()
            if frame is not None:
                # Add overlay
                display_frame = render_frame(
                    frame, info, reward, action, episode, total_episodes
                )

                # Show window
                if render:
                    cv2.imshow("Geometry Dash Evaluation", display_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("Evaluation interrupted by user")
                        return None

                # Record video
                if recorder:
                    recorder.add_frame(frame, info, reward, action)

        # Limit FPS for rendering
        if render:
            time.sleep(1 / 60)

    result = {
        "episode": episode,
        "total_reward": float(episode_reward),
        "max_progress": float(max_progress),
        "steps": steps,
        "died_at": float(died_at) if died_at is not None else None,
        "completed": max_progress >= 100.0,
    }

    logger.info(
        f"Episode {episode} completed: "
        f"reward={episode_reward:.2f}, "
        f"progress={max_progress:.1f}%, "
        f"steps={steps}"
    )

    return result


def main() -> None:
    """Main evaluation function."""
    args = parse_args()

    # Create logs directory
    Path("logs").mkdir(exist_ok=True)

    logger.info("=" * 80)
    logger.info("Geometry Dash Agent Evaluation")
    logger.info("=" * 80)
    logger.info(f"Model: {args.model}")
    logger.info(f"Episodes: {args.episodes}")
    logger.info(f"Render: {args.render}")
    logger.info(f"Record: {args.record}")

    # Load configuration
    try:
        config = Config.from_yaml(args.config)
        logger.info("Configuration loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)

    # Initialize environment
    logger.info("Initializing environment...")
    try:
        render_mode = "rgb_array" if (args.render or args.record) else None
        env = GeometryDashEnv(config=config, render_mode=render_mode)
        logger.info("Environment initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize environment: {e}")
        sys.exit(1)

    # Initialize agent and load model
    logger.info("Loading model...")
    try:
        agent = GDAgent(env=env, config=config)
        agent.load(args.model)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        env.close()
        sys.exit(1)

    # Initialize video recorder if needed
    recorder = None
    if args.record:
        try:
            recorder = VideoRecorder(
                output_path=args.video_path,
                fps=30,
                frame_size=(config.capture.frame_width, config.capture.frame_height),
            )
        except Exception as e:
            logger.error(f"Failed to initialize video recorder: {e}")
            args.record = False

    # Run evaluation
    logger.info("=" * 80)
    logger.info("Starting evaluation...")
    logger.info("=" * 80)

    results = []

    try:
        for episode in range(1, args.episodes + 1):
            result = evaluate_episode(
                agent=agent,
                env=env,
                episode=episode,
                total_episodes=args.episodes,
                deterministic=args.deterministic,
                render=args.render,
                recorder=recorder,
            )

            if result is None:  # User interrupted
                break

            results.append(result)

    except KeyboardInterrupt:
        logger.warning("Evaluation interrupted by user (Ctrl+C)")

    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)

    finally:
        # Cleanup
        if recorder:
            recorder.close()

        if args.render:
            cv2.destroyAllWindows()

        env.close()

    # Calculate statistics
    if len(results) > 0:
        logger.info("=" * 80)
        logger.info("Evaluation Results")
        logger.info("=" * 80)

        # Print episode table
        logger.info("\nEpisode Results:")
        logger.info(
            f"{'Episode':<10} {'Reward':<12} {'Progress':<12} {'Steps':<10} {'Died At':<12}"
        )
        logger.info("-" * 60)

        for result in results:
            died_at_str = (
                f"{result['died_at']:.1f}%" if result["died_at"] is not None else "N/A"
            )
            logger.info(
                f"{result['episode']:<10} "
                f"{result['total_reward']:<12.2f} "
                f"{result['max_progress']:<12.1f} "
                f"{result['steps']:<10} "
                f"{died_at_str:<12}"
            )

        # Calculate summary statistics
        rewards = [r["total_reward"] for r in results]
        progresses = [r["max_progress"] for r in results]
        steps = [r["steps"] for r in results]
        completions = sum(1 for r in results if r["completed"])

        summary = {
            "total_episodes": len(results),
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "max_reward": float(np.max(rewards)),
            "mean_progress": float(np.mean(progresses)),
            "std_progress": float(np.std(progresses)),
            "max_progress": float(np.max(progresses)),
            "mean_steps": float(np.mean(steps)),
            "std_steps": float(np.std(steps)),
            "completion_rate": float(completions / len(results) * 100),
            "episodes": results,
        }

        # Print summary
        logger.info("\n" + "=" * 80)
        logger.info("Summary Statistics")
        logger.info("=" * 80)
        logger.info(f"Total Episodes: {summary['total_episodes']}")
        logger.info(
            f"Mean Reward: {summary['mean_reward']:.2f} ± {summary['std_reward']:.2f}"
        )
        logger.info(f"Max Reward: {summary['max_reward']:.2f}")
        logger.info(
            f"Mean Progress: {summary['mean_progress']:.1f}% ± {summary['std_progress']:.1f}%"
        )
        logger.info(f"Max Progress: {summary['max_progress']:.1f}%")
        logger.info(
            f"Mean Steps: {summary['mean_steps']:.0f} ± {summary['std_steps']:.0f}"
        )
        logger.info(f"Completion Rate: {summary['completion_rate']:.1f}%")

        # Save results to JSON
        try:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            with open(output_path, "w") as f:
                json.dump(summary, f, indent=2)

            logger.info(f"\nResults saved to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")

    else:
        logger.warning("No episodes completed")

    logger.info("=" * 80)
    logger.info("Evaluation completed")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
