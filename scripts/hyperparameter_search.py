"""Hyperparameter search script for Geometry Dash PPO agent."""

import argparse
import csv
import itertools
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.callbacks import CheckpointCallback, ProgressCallback
from src.agent.ppo_agent import GDAgent
from src.config.loader import Config
from src.env.gd_env import GeometryDashEnv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("logs/hparam_search.log")],
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Hyperparameter search for Geometry Dash PPO agent"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="src/config/config.yaml",
        help="Path to config.yaml file",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=500000,
        help="Training timesteps per configuration",
    )

    parser.add_argument(
        "--eval-episodes", type=int, default=5, help="Number of episodes for evaluation"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="logs/hparam_search.csv",
        help="Path to save results CSV",
    )

    return parser.parse_args()


def get_hyperparameter_grid() -> Dict[str, List[Any]]:
    """
    Define hyperparameter search grid.

    Returns:
        Dictionary of hyperparameters and their values to search
    """
    return {
        "learning_rate": [1e-4, 3e-4, 1e-3],
        "n_steps": [1024, 2048, 4096],
        "ent_coef": [0.0, 0.01, 0.05],
    }


def train_and_evaluate(
    config: Config,
    hparams: Dict[str, Any],
    timesteps: int,
    eval_episodes: int,
    run_id: int,
) -> Dict[str, Any]:
    """
    Train and evaluate a single hyperparameter configuration.

    Args:
        config: Base configuration
        hparams: Hyperparameters to override
        timesteps: Training timesteps
        eval_episodes: Number of evaluation episodes
        run_id: Run identifier

    Returns:
        Results dictionary
    """
    logger.info("=" * 80)
    logger.info(f"Run {run_id}: Training with hyperparameters:")
    for key, value in hparams.items():
        logger.info(f"  {key}: {value}")
    logger.info("=" * 80)

    # Override config with hyperparameters
    config.training.learning_rate = hparams["learning_rate"]
    config.training.n_steps = hparams["n_steps"]
    config.training.ent_coef = hparams["ent_coef"]

    # Initialize environment
    try:
        env = GeometryDashEnv(config=config, render_mode=None)
    except Exception as e:
        logger.error(f"Failed to initialize environment: {e}")
        return None

    # Initialize agent
    try:
        agent = GDAgent(env=env, config=config)
        agent.build_model()
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        env.close()
        return None

    # Setup callbacks
    checkpoint_dir = Path(config.logging.checkpoint_dir) / f"hparam_run_{run_id}"
    callbacks = [
        CheckpointCallback(
            save_freq=timesteps,  # Save only at the end
            save_path=str(checkpoint_dir),
            name_prefix="model",
            max_checkpoints=1,
            verbose=0,
        ),
        ProgressCallback(log_freq=10000, verbose=0),
    ]

    # Train
    try:
        agent.train(total_timesteps=timesteps, callbacks=callbacks)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        env.close()
        return None

    # Evaluate
    try:
        eval_results = agent.evaluate(
            env=env, n_episodes=eval_episodes, deterministic=True
        )
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        env.close()
        return None

    # Cleanup
    env.close()

    # Combine results
    results = {
        "run_id": run_id,
        **hparams,
        "max_progress": eval_results["mean_progress"],
        "mean_reward": eval_results["mean_reward"],
        "std_reward": eval_results["std_reward"],
        "completion_rate": eval_results["completion_rate"],
        "mean_steps": eval_results["mean_steps"],
    }

    logger.info(f"Run {run_id} completed: max_progress={results['max_progress']:.1f}%")

    return results


def save_results(results: List[Dict[str, Any]], output_path: str) -> None:
    """
    Save results to CSV file.

    Args:
        results: List of result dictionaries
        output_path: Path to save CSV
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if len(results) == 0:
        logger.warning("No results to save")
        return

    # Write CSV
    fieldnames = results[0].keys()
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    logger.info(f"Results saved to {output_file}")


def plot_heatmap(results: List[Dict[str, Any]], output_dir: str) -> None:
    """
    Plot heatmap of hyperparameter search results.

    Args:
        results: List of result dictionaries
        output_dir: Directory to save plots
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Extract unique values for each hyperparameter
    learning_rates = sorted(set(r["learning_rate"] for r in results))
    n_steps_values = sorted(set(r["n_steps"] for r in results))
    ent_coefs = sorted(set(r["ent_coef"] for r in results))

    # Create heatmap for learning_rate vs n_steps (averaged over ent_coef)
    logger.info("Generating heatmap: learning_rate vs n_steps")

    heatmap_data = np.zeros((len(learning_rates), len(n_steps_values)))

    for i, lr in enumerate(learning_rates):
        for j, n_steps in enumerate(n_steps_values):
            # Average max_progress over all ent_coef values
            matching_results = [
                r["max_progress"]
                for r in results
                if r["learning_rate"] == lr and r["n_steps"] == n_steps
            ]
            if matching_results:
                heatmap_data[i, j] = np.mean(matching_results)

    # Plot heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=n_steps_values,
        yticklabels=[f"{lr:.0e}" for lr in learning_rates],
        cbar_kws={"label": "Max Progress (%)"},
    )
    plt.xlabel("n_steps")
    plt.ylabel("learning_rate")
    plt.title(
        "Hyperparameter Search: Learning Rate vs N Steps\n(averaged over ent_coef)"
    )
    plt.tight_layout()

    heatmap_path = output_path / "heatmap_lr_vs_nsteps.png"
    plt.savefig(heatmap_path, dpi=300)
    logger.info(f"Heatmap saved to {heatmap_path}")
    plt.close()

    # Create bar plot for ent_coef
    logger.info("Generating bar plot: ent_coef comparison")

    ent_coef_means = []
    ent_coef_stds = []

    for ent_coef in ent_coefs:
        matching_results = [
            r["max_progress"] for r in results if r["ent_coef"] == ent_coef
        ]
        ent_coef_means.append(np.mean(matching_results))
        ent_coef_stds.append(np.std(matching_results))

    plt.figure(figsize=(8, 6))
    plt.bar(
        range(len(ent_coefs)),
        ent_coef_means,
        yerr=ent_coef_stds,
        capsize=5,
        color="steelblue",
        alpha=0.7,
    )
    plt.xticks(range(len(ent_coefs)), [str(ec) for ec in ent_coefs])
    plt.xlabel("Entropy Coefficient")
    plt.ylabel("Max Progress (%)")
    plt.title("Hyperparameter Search: Entropy Coefficient Impact")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    barplot_path = output_path / "barplot_ent_coef.png"
    plt.savefig(barplot_path, dpi=300)
    logger.info(f"Bar plot saved to {barplot_path}")
    plt.close()


def print_top_configurations(results: List[Dict[str, Any]], top_k: int = 3) -> None:
    """
    Print top K configurations by max_progress.

    Args:
        results: List of result dictionaries
        top_k: Number of top configurations to print
    """
    # Sort by max_progress
    sorted_results = sorted(results, key=lambda x: x["max_progress"], reverse=True)

    logger.info("=" * 80)
    logger.info(f"Top {top_k} Configurations:")
    logger.info("=" * 80)

    for i, result in enumerate(sorted_results[:top_k], 1):
        logger.info(f"\nRank {i}:")
        logger.info(f"  Run ID: {result['run_id']}")
        logger.info(f"  Learning Rate: {result['learning_rate']:.0e}")
        logger.info(f"  N Steps: {result['n_steps']}")
        logger.info(f"  Entropy Coef: {result['ent_coef']}")
        logger.info(f"  Max Progress: {result['max_progress']:.1f}%")
        logger.info(
            f"  Mean Reward: {result['mean_reward']:.2f} ± {result['std_reward']:.2f}"
        )
        logger.info(f"  Completion Rate: {result['completion_rate']:.1f}%")


def main() -> None:
    """Main hyperparameter search function."""
    args = parse_args()

    # Create logs directory
    Path("logs").mkdir(exist_ok=True)

    logger.info("=" * 80)
    logger.info("Geometry Dash Hyperparameter Search")
    logger.info("=" * 80)
    logger.info(f"Training timesteps per config: {args.timesteps}")
    logger.info(f"Evaluation episodes: {args.eval_episodes}")

    # Load base configuration
    try:
        config = Config.from_yaml(args.config)
        logger.info("Configuration loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)

    # Get hyperparameter grid
    hparam_grid = get_hyperparameter_grid()

    # Generate all combinations
    keys = list(hparam_grid.keys())
    values = list(hparam_grid.values())
    combinations = list(itertools.product(*values))

    logger.info(f"\nHyperparameter grid:")
    for key, vals in hparam_grid.items():
        logger.info(f"  {key}: {vals}")
    logger.info(f"\nTotal configurations: {len(combinations)}")

    # Run search
    results = []

    for run_id, combination in enumerate(combinations, 1):
        hparams = dict(zip(keys, combination))

        try:
            result = train_and_evaluate(
                config=config,
                hparams=hparams,
                timesteps=args.timesteps,
                eval_episodes=args.eval_episodes,
                run_id=run_id,
            )

            if result is not None:
                results.append(result)

                # Save intermediate results
                save_results(results, args.output)

        except KeyboardInterrupt:
            logger.warning("Search interrupted by user (Ctrl+C)")
            break

        except Exception as e:
            logger.error(f"Run {run_id} failed with error: {e}", exc_info=True)
            continue

    # Final results
    if len(results) > 0:
        logger.info("=" * 80)
        logger.info("Hyperparameter Search Completed")
        logger.info("=" * 80)
        logger.info(f"Successful runs: {len(results)}/{len(combinations)}")

        # Save final results
        save_results(results, args.output)

        # Generate plots
        try:
            plot_heatmap(results, "logs/hparam_plots")
        except Exception as e:
            logger.error(f"Failed to generate plots: {e}")

        # Print top configurations
        print_top_configurations(results, top_k=3)

    else:
        logger.warning("No successful runs completed")

    logger.info("=" * 80)
    logger.info("Hyperparameter search finished")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
