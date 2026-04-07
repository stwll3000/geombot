"""Neural network architectures for Geometry Dash agent."""

import logging
from typing import Tuple

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

logger = logging.getLogger(__name__)


class GDFeatureExtractor(BaseFeaturesExtractor):
    """
    CNN Feature Extractor for Geometry Dash observations.

    Architecture based on Nature DQN:
    - Conv2d(4 → 32, kernel=8, stride=4) + ReLU
    - Conv2d(32 → 64, kernel=4, stride=2) + ReLU
    - Conv2d(64 → 64, kernel=3, stride=1) + ReLU
    - Flatten
    - Linear(3136 → 512) + ReLU

    Input: (4, 84, 84) - 4 stacked grayscale frames
    Output: 512-dimensional feature vector
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 512):
        """
        Initialize the feature extractor.

        Args:
            observation_space: Observation space of the environment
            features_dim: Dimension of the output feature vector
        """
        super().__init__(observation_space, features_dim)

        # Extract input dimensions
        n_input_channels = observation_space.shape[0]

        # CNN layers (Nature DQN architecture)
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass with dummy input
        with torch.no_grad():
            dummy_input = torch.zeros(1, *observation_space.shape)
            n_flatten = self.cnn(dummy_input).shape[1]

        # Linear layer
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

        logger.info(
            f"Initialized GDFeatureExtractor: "
            f"input_shape={observation_space.shape}, "
            f"flatten_dim={n_flatten}, "
            f"features_dim={features_dim}, "
            f"total_params={self.count_parameters()}"
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            observations: Batch of observations (batch_size, 4, 84, 84)

        Returns:
            Feature vectors (batch_size, features_dim)
        """
        return self.linear(self.cnn(observations))

    def count_parameters(self) -> int:
        """
        Count total number of trainable parameters.

        Returns:
            Total number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GDLSTMExtractor(BaseFeaturesExtractor):
    """
    CNN + GRU Feature Extractor for temporal dependencies.

    Architecture:
    - Same CNN as GDFeatureExtractor
    - GRU(512, 256) for temporal modeling

    Note: Requires RecurrentPPO from sb3-contrib.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 256,
        hidden_size: int = 256,
    ):
        """
        Initialize the LSTM feature extractor.

        Args:
            observation_space: Observation space of the environment
            features_dim: Dimension of the output feature vector
            hidden_size: Hidden size of the GRU layer
        """
        super().__init__(observation_space, features_dim)

        # Extract input dimensions
        n_input_channels = observation_space.shape[0]

        # CNN layers (same as GDFeatureExtractor)
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass with dummy input
        with torch.no_grad():
            dummy_input = torch.zeros(1, *observation_space.shape)
            n_flatten = self.cnn(dummy_input).shape[1]

        # Linear layer to match GRU input size
        self.linear = nn.Linear(n_flatten, 512)

        # GRU layer for temporal dependencies
        self.gru = nn.GRU(512, hidden_size, batch_first=True)

        # Hidden state
        self.hidden_state = None

        logger.info(
            f"Initialized GDLSTMExtractor: "
            f"input_shape={observation_space.shape}, "
            f"flatten_dim={n_flatten}, "
            f"hidden_size={hidden_size}, "
            f"features_dim={features_dim}, "
            f"total_params={self.count_parameters()}"
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            observations: Batch of observations (batch_size, 4, 84, 84)

        Returns:
            Feature vectors (batch_size, features_dim)
        """
        batch_size = observations.shape[0]

        # CNN features
        cnn_features = self.cnn(observations)
        linear_features = torch.relu(self.linear(cnn_features))

        # Reshape for GRU: (batch_size, seq_len=1, features)
        linear_features = linear_features.unsqueeze(1)

        # Initialize hidden state if needed
        if self.hidden_state is None or self.hidden_state.shape[1] != batch_size:
            self.hidden_state = torch.zeros(
                1, batch_size, self.gru.hidden_size, device=observations.device
            )

        # GRU forward pass
        gru_out, self.hidden_state = self.gru(linear_features, self.hidden_state)

        # Detach hidden state to prevent backprop through time
        self.hidden_state = self.hidden_state.detach()

        # Return last output (squeeze seq_len dimension)
        return gru_out.squeeze(1)

    def reset_hidden_state(self) -> None:
        """Reset the hidden state (call at episode start)."""
        self.hidden_state = None

    def count_parameters(self) -> int:
        """
        Count total number of trainable parameters.

        Returns:
            Total number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ActivationHook:
    """Hook for capturing activation maps from CNN layers."""

    def __init__(self):
        """Initialize the hook."""
        self.activations = []

    def __call__(self, module: nn.Module, input: Tuple, output: torch.Tensor) -> None:
        """
        Hook function to capture activations.

        Args:
            module: The layer module
            input: Input to the layer
            output: Output from the layer
        """
        self.activations.append(output.detach().cpu())

    def clear(self) -> None:
        """Clear stored activations."""
        self.activations = []


def register_activation_hooks(model: nn.Module) -> dict:
    """
    Register forward hooks on all Conv2d layers to capture activations.

    Args:
        model: The neural network model

    Returns:
        Dictionary mapping layer names to ActivationHook objects
    """
    hooks = {}

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hook = ActivationHook()
            module.register_forward_hook(hook)
            hooks[name] = hook
            logger.debug(f"Registered activation hook on layer: {name}")

    return hooks
