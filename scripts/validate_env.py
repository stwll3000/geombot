"""Environment validation script."""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from gymnasium.utils.env_checker import check_env

from src.config.loader import load_config
from src.env.gd_env import GeometryDashEnv


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Validate Geometry Dash environment."""
    logger.info("=" * 60)
    logger.info("Starting Environment Validation")
    logger.info("=" * 60)

    # Load configuration
    try:
        config = load_config()
        logger.info("Configuration loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return

    # Initialize environment
    try:
        env = GeometryDashEnv(config, render_mode=None, use_memory_reader=False)
        logger.info("Environment initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize environment: {e}")
        logger.info("Make sure Geometry Dash is running!")
        return

    # Run gymnasium environment checker
    logger.info("\n" + "=" * 60)
    logger.info("Running Gymnasium Environment Checker")
    logger.info("=" * 60)

    try:
        check_env(env.unwrapped)
        logger.info("✓ Environment passed all checks!")
    except Exception as e:
        logger.error(f"✗ Environment check failed: {e}")
        return

    # Run test episodes
    logger.info("\n" + "=" * 60)
    logger.info("Running Test Episodes with Random Actions")
    logger.info("=" * 60)

    n_episodes = 3
    max_steps_per_episode = 100

    all_rewards = []
    episode_stats = []

    for episode in range(n_episodes):
        logger.info(f"\n--- Episode {episode + 1}/{n_episodes} ---")

        try:
            obs, info = env.reset()
            logger.info(f"Reset complete. Observation shape: {obs.shape}")
        except Exception as e:
            logger.error(f"Failed to reset environment: {e}")
            continue

        episode_reward = 0.0
        episode_rewards = []
        step_count = 0

        for step in range(max_steps_per_episode):
            # Sample random action
            action = env.action_space.sample()

            try:
                obs, reward, terminated, truncated, info = env.step(action)

                episode_reward += reward
                episode_rewards.append(reward)
                step_count += 1

                # Log every 20 steps
                if step % 20 == 0:
                    logger.info(
                        f"Step {step:3d} | Action: {action} | "
                        f"Reward: {reward:6.2f} | Progress: {info['progress']:5.1f}% | "
                        f"Mode: {info['player_mode']:8s} | Terminated: {terminated}"
                    )

                if terminated or truncated:
                    logger.info(f"Episode ended at step {step}")
                    break

            except Exception as e:
                logger.error(f"Error during step {step}: {e}")
                break

        # Episode summary
        logger.info(f"\nEpisode {episode + 1} Summary:")
        logger.info(f"  Total Steps: {step_count}")
        logger.info(f"  Total Reward: {episode_reward:.2f}")
        logger.info(f"  Mean Reward: {np.mean(episode_rewards):.3f}")
        logger.info(f"  Max Progress: {info['progress']:.1f}%")

        all_rewards.extend(episode_rewards)
        episode_stats.append(
            {
                "episode": episode + 1,
                "steps": step_count,
                "total_reward": episode_reward,
                "max_progress": info["progress"],
            }
        )

    # Overall statistics
    logger.info("\n" + "=" * 60)
    logger.info("Overall Statistics")
    logger.info("=" * 60)

    if all_rewards:
        logger.info(
            f"Total steps across all episodes: {sum(s['steps'] for s in episode_stats)}"
        )
        logger.info(
            f"Mean episode reward: {np.mean([s['total_reward'] for s in episode_stats]):.2f}"
        )
        logger.info(
            f"Std episode reward: {np.std([s['total_reward'] for s in episode_stats]):.2f}"
        )
        logger.info(
            f"Mean max progress: {np.mean([s['max_progress'] for s in episode_stats]):.1f}%"
        )
        logger.info(
            f"Best progress: {max(s['max_progress'] for s in episode_stats):.1f}%"
        )

        # Plot reward distribution
        logger.info("\nGenerating reward distribution plot...")

        try:
            plt.figure(figsize=(10, 6))
            plt.hist(all_rewards, bins=50, edgecolor="black", alpha=0.7)
            plt.xlabel("Reward")
            plt.ylabel("Frequency")
            plt.title("Reward Distribution Across All Episodes")
            plt.grid(True, alpha=0.3)

            # Add statistics
            plt.axvline(
                np.mean(all_rewards),
                color="r",
                linestyle="--",
                label=f"Mean: {np.mean(all_rewards):.3f}",
            )
            plt.axvline(
                np.median(all_rewards),
                color="g",
                linestyle="--",
                label=f"Median: {np.median(all_rewards):.3f}",
            )
            plt.legend()

            # Save plot
            output_path = (
                Path(__file__).parent.parent / "logs" / "reward_distribution.png"
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Plot saved to: {output_path}")

        except Exception as e:
            logger.error(f"Failed to generate plot: {e}")

    # Measure FPS
    logger.info("\n" + "=" * 60)
    logger.info("Measuring Environment FPS")
    logger.info("=" * 60)

    try:
        import time

        env.reset()
        n_steps = 50
        start_time = time.time()

        for _ in range(n_steps):
            action = env.action_space.sample()
            env.step(action)

        elapsed = time.time() - start_time
        fps = n_steps / elapsed

        logger.info(f"Environment FPS: {fps:.2f} steps/second")
        logger.info(f"Average step time: {elapsed / n_steps * 1000:.2f} ms")

    except Exception as e:
        logger.error(f"Failed to measure FPS: {e}")

    # Cleanup
    logger.info("\n" + "=" * 60)
    logger.info("Cleaning up...")
    env.close()
    logger.info("Validation complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
