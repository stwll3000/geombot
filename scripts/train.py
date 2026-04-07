"""Training script for Geometry Dash PPO agent."""

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.callbacks import (
    BestModelCallback,
    CheckpointCallback,
    EarlyStoppingCallback,
    ProgressCallback,
)
from src.agent.ppo_agent import GDAgent
from src.config.loader import Config
from src.env.gd_env import GeometryDashEnv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("logs/training.log")],
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(description="Train PPO agent for Geometry Dash")

    parser.add_argument(
        "--config",
        type=str,
        default="src/config/config.yaml",
        help="Path to config.yaml file",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )

    parser.add_argument(
        "--level",
        type=str,
        default="Stereo Madness",
        help="Name of the Geometry Dash level",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total_timesteps from config",
    )

    parser.add_argument(
        "--wandb", action="store_true", help="Enable Weights & Biases logging"
    )

    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--no-validation", action="store_true", help="Skip environment validation check"
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    logger.info(f"Set random seed to {seed}")


def setup_wandb(config: Config, args: argparse.Namespace) -> None:
    """
    Setup Weights & Biases logging.

    Args:
        config: Configuration object
        args: Command line arguments
    """
    try:
        import wandb

        wandb.init(
            project="geometry-dash-ai",
            name=f"ppo_{args.level.replace(' ', '_')}",
            config={
                "level": args.level,
                "algorithm": config.training.algorithm,
                "learning_rate": config.training.learning_rate,
                "n_steps": config.training.n_steps,
                "batch_size": config.training.batch_size,
                "n_epochs": config.training.n_epochs,
                "gamma": config.training.gamma,
                "clip_range": config.training.clip_range,
                "ent_coef": config.training.ent_coef,
            },
            sync_tensorboard=True,
        )

        logger.info("Initialized Weights & Biases logging")
    except ImportError:
        logger.warning("wandb not installed, skipping W&B logging")
    except Exception as e:
        logger.error(f"Failed to initialize wandb: {e}")


def main() -> None:
    """Main training function."""
    args = parse_args()

    # Create logs directory
    Path("logs").mkdir(exist_ok=True)

    logger.info("=" * 80)
    logger.info("Geometry Dash PPO Training")
    logger.info("=" * 80)
    logger.info(f"Config: {args.config}")
    logger.info(f"Level: {args.level}")
    logger.info(f"Resume: {args.resume}")

    # Load configuration
    try:
        config = Config.from_yaml(args.config)
        logger.info("Configuration loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)

    # Override config with command line arguments
    if args.timesteps is not None:
        config.training.total_timesteps = args.timesteps
        logger.info(f"Overriding total_timesteps to {args.timesteps}")

    if args.wandb:
        config.logging.use_wandb = True

    # Set random seed
    if args.seed is not None:
        set_seed(args.seed)

    # Setup W&B if enabled
    if config.logging.use_wandb:
        setup_wandb(config, args)

    # Initialize environment
    logger.info("Initializing environment...")
    try:
        env = GeometryDashEnv(config=config, render_mode=None)
        logger.info("Environment initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize environment: {e}")
        sys.exit(1)

    # Validate environment
    if not args.no_validation:
        logger.info("Validating environment...")
        try:
            check_env(env, warn=True)
            logger.info("Environment validation passed")
        except Exception as e:
            logger.error(f"Environment validation failed: {e}")
            logger.warning("Continuing anyway... (use --no-validation to skip)")

    # Initialize agent
    logger.info("Initializing agent...")
    try:
        agent = GDAgent(env=env, config=config)

        if args.resume:
            logger.info(f"Loading model from {args.resume}")
            agent.load(args.resume)
        else:
            logger.info("Building new model")
            agent.build_model()

        logger.info("Agent initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        env.close()
        sys.exit(1)

    # Setup callbacks
    logger.info("Setting up callbacks...")
    callbacks = [
        CheckpointCallback(
            save_freq=config.training.checkpoint_freq,
            save_path=config.logging.checkpoint_dir,
            name_prefix="model",
            max_checkpoints=5,
            verbose=1,
        ),
        ProgressCallback(log_freq=1000, verbose=1),
        BestModelCallback(
            check_freq=10000,
            save_path=str(Path(config.logging.checkpoint_dir) / "best_model"),
            verbose=1,
        ),
        EarlyStoppingCallback(
            check_freq=10000, patience_steps=500000, min_improvement=1.0, verbose=1
        ),
    ]

    # Start training
    logger.info("=" * 80)
    logger.info(f"Starting training for {config.training.total_timesteps} timesteps")
    logger.info("=" * 80)

    try:
        agent.train(
            total_timesteps=config.training.total_timesteps, callbacks=callbacks
        )

        logger.info("Training completed successfully")

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user (Ctrl+C)")
        logger.info("Saving model before exit...")

        try:
            save_path = Path(config.logging.checkpoint_dir) / "interrupted_model"
            agent.save(str(save_path))
            logger.info(f"Model saved to {save_path}.zip")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")

    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        env.close()
        sys.exit(1)

    # Save final model
    logger.info("Saving final model...")
    try:
        final_path = Path(config.logging.checkpoint_dir) / "final_model"
        agent.save(str(final_path))
        logger.info(f"Final model saved to {final_path}.zip")
    except Exception as e:
        logger.error(f"Failed to save final model: {e}")

    # Evaluate final model
    logger.info("=" * 80)
    logger.info("Evaluating final model...")
    logger.info("=" * 80)

    try:
        results = agent.evaluate(env=env, n_episodes=10, deterministic=True)

        logger.info("Evaluation Results:")
        logger.info(
            f"  Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}"
        )
        logger.info(
            f"  Mean Progress: {results['mean_progress']:.1f}% ± {results['std_progress']:.1f}%"
        )
        logger.info(f"  Completion Rate: {results['completion_rate']:.1f}%")
        logger.info(f"  Mean Steps: {results['mean_steps']:.0f}")

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")

    # Cleanup
    logger.info("Cleaning up...")
    env.close()

    if config.logging.use_wandb:
        try:
            import wandb

            wandb.finish()
        except:
            pass

    logger.info("=" * 80)
    logger.info("Training session completed")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
