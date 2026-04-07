"""Configuration loader for GD AI Bot."""

import os
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import yaml
from dotenv import load_dotenv


logger = logging.getLogger(__name__)


class ConfigSection:
    """Base class for configuration sections."""

    def __init__(self, data: Dict[str, Any]) -> None:
        """Initialize configuration section.

        Args:
            data: Dictionary containing configuration values
        """
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, ConfigSection(value))
            else:
                setattr(self, key, value)

    def __repr__(self) -> str:
        """Return string representation of config section."""
        attrs = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        return f"{self.__class__.__name__}({attrs})"

    def to_dict(self) -> Dict[str, Any]:
        """Convert config section to dictionary.

        Returns:
            Dictionary representation of config section
        """
        result = {}
        for key, value in self.__dict__.items():
            if not key.startswith("_"):
                if isinstance(value, ConfigSection):
                    result[key] = value.to_dict()
                else:
                    result[key] = value
        return result


class Config:
    """Main configuration class for GD AI Bot."""

    def __init__(
        self,
        capture: Dict[str, Any],
        game: Dict[str, Any],
        env: Dict[str, Any],
        training: Dict[str, Any],
        logging: Dict[str, Any],
    ) -> None:
        """Initialize configuration.

        Args:
            capture: Screen capture settings
            game: Game-specific settings
            env: Environment settings
            training: Training hyperparameters
            logging: Logging configuration
        """
        self.capture = ConfigSection(capture)
        self.game = ConfigSection(game)
        self.env = ConfigSection(env)
        self.training = ConfigSection(training)
        self.logging = ConfigSection(logging)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load configuration from YAML file.

        Args:
            path: Path to YAML configuration file

        Returns:
            Config object with loaded settings

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        logger.info(f"Loading configuration from {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            logger.error(f"Failed to parse YAML configuration: {e}")
            raise

        # Load environment variables
        load_dotenv()

        # Apply environment variable overrides
        data = cls._apply_env_overrides(data)

        return cls(
            capture=data.get("capture", {}),
            game=data.get("game", {}),
            env=data.get("env", {}),
            training=data.get("training", {}),
            logging=data.get("logging", {}),
        )

    @staticmethod
    def _apply_env_overrides(data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply environment variable overrides to configuration.

        Environment variables should be prefixed with 'GD_' and use
        double underscores to separate nested keys.
        Example: GD_TRAINING__LEARNING_RATE=0.001

        Args:
            data: Configuration dictionary

        Returns:
            Configuration dictionary with environment overrides applied
        """
        env_prefix = "GD_"

        for env_key, env_value in os.environ.items():
            if not env_key.startswith(env_prefix):
                continue

            # Remove prefix and split by double underscore
            key_path = env_key[len(env_prefix) :].lower().split("__")

            # Navigate to the correct nested dictionary
            current = data
            for key in key_path[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]

            # Convert value to appropriate type
            final_key = key_path[-1]
            try:
                # Try to parse as number
                if "." in env_value:
                    current[final_key] = float(env_value)
                else:
                    current[final_key] = int(env_value)
            except ValueError:
                # Try to parse as boolean
                if env_value.lower() in ("true", "false"):
                    current[final_key] = env_value.lower() == "true"
                else:
                    # Keep as string
                    current[final_key] = env_value

            logger.debug(f"Applied environment override: {env_key} = {env_value}")

        return data

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary.

        Returns:
            Dictionary representation of configuration
        """
        return {
            "capture": self.capture.to_dict(),
            "game": self.game.to_dict(),
            "env": self.env.to_dict(),
            "training": self.training.to_dict(),
            "logging": self.logging.to_dict(),
        }

    def save(self, path: Union[str, Path]) -> None:
        """Save configuration to YAML file.

        Args:
            path: Path to save configuration file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving configuration to {path}")

        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def __repr__(self) -> str:
        """Return string representation of configuration."""
        return (
            f"Config(\n"
            f"  capture={self.capture},\n"
            f"  game={self.game},\n"
            f"  env={self.env},\n"
            f"  training={self.training},\n"
            f"  logging={self.logging}\n"
            f")"
        )


def load_config(path: Optional[Union[str, Path]] = None) -> Config:
    """Load configuration from default or specified path.

    Args:
        path: Optional path to configuration file.
              If None, uses CONFIG_PATH env var or default location.

    Returns:
        Loaded configuration object
    """
    if path is None:
        # Try environment variable first
        path = os.getenv("CONFIG_PATH", "src/config/config.yaml")

    return Config.from_yaml(path)
