# 🎮 GD AI Bot

AI agent that learns to play Geometry Dash using reinforcement learning (PPO).

## Overview

This project implements a deep reinforcement learning agent that learns to play Geometry Dash by observing the game screen and controlling keyboard inputs. The agent uses Proximal Policy Optimization (PPO) with a CNN feature extractor to process visual observations.

## Architecture

```
Game Window → Screen Capture → Preprocessor → Gym Environment → PPO Agent → Actions
     ↑                                                                          ↓
     └──────────────────────────────── Input Controller ─────────────────────┘
```

## Features

- Real-time screen capture using DXCam (Windows) or MSS (cross-platform)
- Custom Gymnasium environment for Geometry Dash
- CNN-based feature extraction (Nature DQN architecture)
- PPO training with Stable-Baselines3
- Comprehensive reward system with progress tracking
- TensorBoard and WandB logging support
- Checkpoint management and model evaluation

## Requirements

- Python 3.10+
- Windows 10/11 (for DXCam and Windows API features)
- Geometry Dash (Steam version recommended)
- CUDA-capable GPU (optional, but recommended for training)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/gd-ai-bot.git
cd gd-ai-bot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your settings
```

## Quick Start

1. Launch Geometry Dash and open a level
2. Run training:
```bash
python scripts/train.py --config src/config/config.yaml --level "Stereo Madness"
```

3. Monitor training:
```bash
tensorboard --logdir logs/
```

## Project Structure

```
gd-ai-bot/
├── src/
│   ├── capture/        # Screen capture and preprocessing
│   ├── env/            # Gymnasium environment
│   ├── agent/          # Neural networks and PPO agent
│   ├── memory/         # Replay buffers
│   ├── utils/          # Logging, visualization, utilities
│   └── config/         # Configuration management
├── scripts/            # Training and evaluation scripts
├── logs/               # TensorBoard logs
├── checkpoints/        # Saved model weights
├── tests/              # Unit and integration tests
└── notebooks/          # Jupyter notebooks for analysis
```

## Configuration

Key parameters in `config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `capture.fps_target` | 60 | Target FPS for screen capture |
| `capture.obs_width` | 84 | Observation width after resize |
| `env.reward_alive` | 0.1 | Reward per alive step |
| `env.penalty_death` | -10.0 | Penalty for dying |
| `training.algorithm` | PPO | RL algorithm |
| `training.total_timesteps` | 10M | Total training steps |
| `training.learning_rate` | 3e-4 | Learning rate |

## Results

Training results will be added here after experiments.

| Timesteps | Max Progress | Completion Rate | Notes |
|-----------|--------------|-----------------|-------|
| TBD | TBD | TBD | Baseline |

## Known Issues

- DXCam requires Windows 10/11 with DirectX support
- Memory reading may not work with all GD versions
- High CPU usage during screen capture at 60 FPS

## Roadmap

- [ ] Multi-level curriculum learning
- [ ] LSTM/GRU for temporal dependencies
- [ ] Imitation learning from human demonstrations
- [ ] Support for custom levels
- [ ] Linux/macOS support

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.
